"""Prometheus text-format /metrics with zero new dependencies (Phase 0 RED/USE).

Hand-rolled exposition (the pull script does not reinstall deps on deploy, so
adding prometheus_client would fail the next tag). A pure-ASGI middleware
records every request's count, in-flight and full duration — INCLUDING the
whole streamed body, which BaseHTTPMiddleware would not see — keyed by a
coarse route class and status. Gauges are read live from app state.

Scrape with the same bearer token as any API call:
  curl -H "Authorization: Bearer $TOKEN" https://host:8443/metrics
"""
from __future__ import annotations
import time
from collections import defaultdict

_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


def route_class(path: str) -> str:
    if path.startswith("/v1/chat/"):        return "chat"
    if path.startswith("/v1/completions"):  return "completions"
    if path.startswith("/v1/embeddings"):   return "embeddings"
    if path.startswith("/v1/messages"):     return "messages"
    if path.startswith("/v1/responses"):    return "responses"
    if path.startswith("/v1/images") or path.startswith("/v1/video"): return "media"
    if path.startswith("/v1/admin") or path.startswith("/admin"):     return "admin"
    if path in ("/health", "/metrics"):     return path.strip("/")
    if path.startswith("/v1/"):             return "other_v1"
    return "other"


class Metrics:
    def __init__(self):
        self.requests_total = defaultdict(int)          # (route, status) -> n
        self.in_flight = defaultdict(int)               # route -> n
        self.duration_sum = defaultdict(float)
        self.duration_count = defaultdict(int)
        self.duration_buckets = defaultdict(lambda: [0] * len(_BUCKETS))
        self.route_only_refusals = defaultdict(int)     # (group, served) -> n  (v0.3.17)
        self.started = time.time()

    def observe(self, route: str, status: int, seconds: float) -> None:
        self.requests_total[(route, status)] += 1
        self.duration_sum[route] += seconds
        self.duration_count[route] += 1
        b = self.duration_buckets[route]
        for i, le in enumerate(_BUCKETS):
            if seconds <= le:
                b[i] += 1

    def render(self, app_state, cfg) -> str:
        L = []
        def h(name, typ, help_): L.append(f"# HELP {name} {help_}\n# TYPE {name} {typ}")
        h("llm_gateway_requests_total", "counter", "Requests by route class and HTTP status.")
        for (r, s), n in sorted(self.requests_total.items()):
            L.append(f'llm_gateway_requests_total{{route="{r}",status="{s}"}} {n}')
        h("llm_gateway_requests_in_flight", "gauge", "Requests currently being served (streams count until the last byte).")
        for r, n in sorted(self.in_flight.items()):
            L.append(f'llm_gateway_requests_in_flight{{route="{r}"}} {n}')
        h("llm_gateway_request_duration_seconds", "histogram", "Full request duration incl. streamed body.")
        for r in sorted(self.duration_count):
            for i, le in enumerate(_BUCKETS):
                L.append(f'llm_gateway_request_duration_seconds_bucket{{route="{r}",le="{le}"}} {self.duration_buckets[r][i]}')
            L.append(f'llm_gateway_request_duration_seconds_bucket{{route="{r}",le="+Inf"}} {self.duration_count[r]}')
            L.append(f'llm_gateway_request_duration_seconds_sum{{route="{r}"}} {self.duration_sum[r]:.3f}')
            L.append(f'llm_gateway_request_duration_seconds_count{{route="{r}"}} {self.duration_count[r]}')
        reg = getattr(app_state, "registry", None)
        if reg is not None:
            h("llm_gateway_forwards_open", "gauge", "Live SSH port-forwards to workers (each a channel on the single ControlMaster).")
            L.append(f"llm_gateway_forwards_open {len(getattr(reg, '_forwards', {}))}")
            h("llm_gateway_forwards_draining", "gauge", "Forwards kept alive for in-flight requests after a worker swap.")
            L.append(f"llm_gateway_forwards_draining {len(getattr(reg, '_draining_forwards', []))}")
            h("llm_gateway_submits_in_flight", "gauge", "Worker submissions (qsub) currently in progress.")
            L.append(f"llm_gateway_submits_in_flight {getattr(reg, '_submits_in_flight', 0)}")
            h("llm_gateway_workers", "gauge", "Workers in the registry cache by state.")
            by = defaultdict(int)
            for w in getattr(reg, "_cache", {}).values():
                by[w.state] += 1
            for st, n in sorted(by.items()):
                L.append(f'llm_gateway_workers{{state="{st}"}} {n}')
            # Step-0 (v0.3.17): route-only aliases. A gap = a consumer group's
            # route-only model with no ready provider worker (consumers get 503).
            h("llm_gateway_route_only_gap", "gauge", "1 for each route-only (group, model) with no ready provider worker.")
            try:
                for gp in reg.route_only_gaps(cfg):
                    L.append(f'llm_gateway_route_only_gap{{group="{gp["group"]}",model="{gp["model"]}"}} 1')
            except Exception:
                pass
        h("llm_gateway_route_only_refusals_total", "counter", "Cold-boot requests refused because the model is route-only for the group.")
        for (g, m), n in sorted(self.route_only_refusals.items()):
            L.append(f'llm_gateway_route_only_refusals_total{{group="{g}",model="{m}"}} {n}')
        try:                                             # v0.3.19: fd leak watch (EMFILE 2026-09-08)
            from .main import _fd_census
            fc = _fd_census()
            h("llm_gateway_open_fds", "gauge", "Open file descriptors of the gateway process by target class.")
            for k, v in sorted(fc.items()):
                if k not in ("total", "limit_soft"):
                    L.append(f'llm_gateway_open_fds{{kind="{k}"}} {v}')
            L.append(f'llm_gateway_open_fds{{kind="total"}} {fc.get("total", 0)}')
            h("llm_gateway_open_fds_limit", "gauge", "Soft RLIMIT_NOFILE of the gateway process.")
            L.append(f'llm_gateway_open_fds_limit {fc.get("limit_soft", 0)}')
        except Exception:
            pass
        h("llm_gateway_loop_alive", "gauge", "1 if the background loop task is running, 0 otherwise.")
        for name in ("replacement_task", "failover_task", "config_reload_task"):
            t = getattr(app_state, name, None)
            L.append(f'llm_gateway_loop_alive{{loop="{name.removesuffix("_task")}"}} {1 if (t is not None and not t.done()) else 0}')
        pg = getattr(app_state, "pg", None)
        if pg is not None and pg.enabled:
            st = pg.status()
            h("llm_gateway_postgres_connected", "gauge", "1 if the Postgres mirror writer is connected.")
            L.append(f"llm_gateway_postgres_connected {1 if st['connected'] else 0}")
            h("llm_gateway_postgres_queue", "gauge", "Writes waiting in the mirror queue.")
            L.append(f"llm_gateway_postgres_queue {st['queued']}")
            h("llm_gateway_postgres_writes_total", "counter", "Mirror writes by outcome.")
            for k in ("written", "dropped", "errors"):
                L.append(f'llm_gateway_postgres_writes_total{{outcome="{k}"}} {st[k]}')
        reg = getattr(app_state, "registry", None)
        ls = getattr(reg, "lease_stats", None) if reg is not None else None
        if ls and ls.get("mode") != "off":
            h("llm_gateway_submit_lease_events_total", "counter", "Submit-lease outcomes (Phase 2), by kind.")
            for k in ("agree", "disagree", "acquire_ok", "acquire_denied", "db_errors", "fallbacks"):
                L.append(f'llm_gateway_submit_lease_events_total{{kind="{k}"}} {ls[k]}')
            h("llm_gateway_submit_lease_enforce", "gauge", "1 if leases are authoritative (enforce), 0 in shadow.")
            L.append(f"llm_gateway_submit_lease_enforce {1 if ls['mode'] == 'enforce' else 0}")
        rs = getattr(reg, "registry_stats", None) if reg is not None else None
        if rs and rs.get("mode") != "off":
            h("llm_gateway_registry_events_total", "counter", "Self-registration registry outcomes (Phase 2), by kind.")
            for k in ("self_registrations", "agree", "disagree", "db_errors", "fallbacks"):
                L.append(f'llm_gateway_registry_events_total{{kind="{k}"}} {rs[k]}')
            h("llm_gateway_registry_fs_only_workers", "gauge", "Workers on shared storage that have not self-registered (must be 0 before enforce).")
            L.append(f"llm_gateway_registry_fs_only_workers {rs.get('fs_only', 0)}")
            h("llm_gateway_registry_enforce", "gauge", "1 if the DB is the registry (enforce), 0 in shadow.")
            L.append(f"llm_gateway_registry_enforce {1 if rs['mode'] == 'enforce' else 0}")
        h("llm_gateway_passive", "gauge", "1 if this gateway is the passive standby.")
        L.append(f"llm_gateway_passive {1 if cfg.passive else 0}")
        h("llm_gateway_uptime_seconds", "gauge", "Seconds since process start.")
        L.append(f"llm_gateway_uptime_seconds {time.time() - self.started:.0f}")
        return "\n".join(L) + "\n"


class MetricsMiddleware:
    """Pure ASGI: times the request until the final body message is sent, so a
    30-second SSE stream records 30 s, not the time-to-headers."""
    def __init__(self, app, metrics: Metrics):
        self.app, self.m = app, metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        route = route_class(scope.get("path", ""))
        status = 0; t0 = time.perf_counter(); done = False
        self.m.in_flight[route] += 1

        async def send_wrapped(message):
            nonlocal status, done
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                if not done:
                    done = True
                    self.m.in_flight[route] -= 1
                    self.m.observe(route, status, time.perf_counter() - t0)
            await send(message)
        try:
            await self.app(scope, receive, send_wrapped)
        finally:
            if not done:
                done = True
                self.m.in_flight[route] -= 1
                self.m.observe(route, status or 499, time.perf_counter() - t0)
