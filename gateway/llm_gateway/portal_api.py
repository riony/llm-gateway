"""v0.4.2 portal foundation: the read-only views a member sees about THEMSELVES and the
models THEY can use (the internal user-platform plan, FUTURE_WORK item 14).

Two pure computations, so `/v1/me/usage`, `/v1/status` and the portal pages answer alike:

  usage_window(rows, ...)      own usage over 1 h / 24 h / 7 d / 30 d in hour or day
                               buckets, by model and by token label, error classes,
                               latency and TTFT percentiles, usage-quality coverage
  status_view(cfg, registry, ctx)   the models the caller can actually use, each with a
                               state from the registry SNAPSHOT (never a refresh):
                               ready | booting | cold | unavailable | unknown

Rules carried from item 14: a page read touches caches and bounded ledger reads only
(no SSH, no PBS, no worker); cached tokens are a component of prompt tokens, never an
extra total; rows that reported no usage are "unreported", never zero-cost; rows from
before the instrumentation are "unknown"; no node names, raw job ids, other tenants'
identities or request content in a member response.
"""
from __future__ import annotations

import csv
import io
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

RANGES = {"1h": 3600, "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
BUCKETS = {"hour": 3600, "day": 86400}
ROW_LIMIT = 200_000
MAX_CUSTOM_RANGE_SECONDS = 90 * 86400
SGT_OFFSET = 8 * 3600
SGT_TZ = timezone(timedelta(seconds=SGT_OFFSET))
SGT_TZ_NAME = "Asia/Singapore"
WEEKDAYS_SGT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sgt_day_start(ts: int) -> int:
    """Return the UTC epoch timestamp of 00:00:00 Asia/Singapore for the day containing ts."""
    return ts - ((ts + SGT_OFFSET) % 86400)


def _sgt_date_str(ts: int) -> str:
    """Format a UTC epoch timestamp as YYYY-MM-DD in Asia/Singapore (UTC+8)."""
    return time.strftime("%Y-%m-%d", time.gmtime(ts + SGT_OFFSET))


def _parse_bound(val: str | int, *, is_end: bool = False) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    s = str(val or "").strip()
    if not s:
        raise ValueError("empty timestamp bound")
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=SGT_TZ)
        except ValueError as e:
            raise ValueError(f"invalid date {val!r}: expected YYYY-MM-DD") from e
        ts = int(dt.timestamp())
        return ts + 86400 if is_end else ts
    try:
        norm = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(norm)
    except ValueError as e:
        raise ValueError(f"invalid timestamp {val!r}: expected epoch seconds or YYYY-MM-DD") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=SGT_TZ)
    return int(dt.timestamp())


def parse_window_bounds(
    range_key: str = "24h",
    bucket: str = "hour",
    *,
    since: "str | int | None" = None,
    until: "str | int | None" = None,
    now: "float | None" = None,
) -> tuple[str, str, int, int]:
    """Validate and resolve (effective_range_key, bucket, since_epoch, until_epoch)."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket must be one of {sorted(BUCKETS)}")
    if since is not None or until is not None:
        if since is None or until is None:
            raise ValueError("both since and until are required for a custom range")
        since_ts = _parse_bound(since, is_end=False)
        until_ts = _parse_bound(until, is_end=True)
        if since_ts <= 0 or until_ts <= 0:
            raise ValueError("since and until must be positive timestamps")
        if since_ts >= until_ts:
            raise ValueError("since must be earlier than until")
        if until_ts - since_ts > MAX_CUSTOM_RANGE_SECONDS:
            raise ValueError("custom range cannot exceed 90 days")
        return ("custom", bucket, since_ts, until_ts)
    if range_key not in RANGES:
        raise ValueError(f"range must be one of {sorted(RANGES)}")
    now_ts = time.time() if now is None else now
    until_ts = int(now_ts) + 1
    since_ts = until_ts - RANGES[range_key]
    return (range_key, bucket, since_ts, until_ts)


# ----------------------------------------------------------------- usage window
def _pct(sorted_vals: list[int], p: float) -> int | None:
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1, math.ceil(p * len(sorted_vals)) - 1))
    return int(sorted_vals[k])


@dataclass
class _Agg:
    requests: int = 0
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    errors: int = 0
    latency: list = field(default_factory=list)
    ttft: list = field(default_factory=list)

    def add(self, r: dict) -> None:
        self.requests += 1
        self.prompt += int(r["prompt_tokens"] or 0)
        self.completion += int(r["completion_tokens"] or 0)
        self.cached += int(r["cached_tokens"] or 0)
        st = int(r["status"] or 0)
        if not (200 <= st < 400):
            self.errors += 1
        else:
            self.latency.append(int(r["latency_ms"] or 0))
            d, f = r.get("t_dispatched_ms"), r.get("t_first_output_ms")
            if r.get("stream") not in (0, False) and d is not None and f is not None and f >= d:
                self.ttft.append(int(f) - int(d))

    def out(self, with_percentiles: bool = True) -> dict:
        d = {
            "requests": self.requests,
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "cached_tokens": self.cached,
            "total_tokens": self.prompt + self.completion,
            "errors": self.errors,
        }
        if with_percentiles:
            lat, ttft = sorted(self.latency), sorted(self.ttft)
            d["latency_ms"] = {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95), "n": len(lat)}
            d["ttft_ms"] = {
                "p50": _pct(ttft, 0.5),
                "p95": _pct(ttft, 0.95),
                "n": len(ttft),
                "estimate": True,  # from chunk timing, streams only
            }
        return d


def caller_model_names(cfg, ctx) -> "set[str] | None":
    """The model names this caller may send (what /v1/models and _resolve_model accept):
    their group's bootable and route-only served names plus its aliases, cut down by a
    per-token allow-list. None = unrestricted (superadmin, or a group without a spec)."""
    group = getattr(cfg, "groups", {}).get(ctx.group)
    allowed = set(getattr(ctx, "allowed_models", ()) or ())
    if getattr(ctx, "is_superadmin", False) or group is None:
        return allowed or None
    names = set(group.models) | set(group.routed_models) | {a for a, t in group.aliases.items() if t}
    return names & allowed if allowed else names


def is_scheme_ctx(ctx) -> bool:
    """Return whether the caller context represents a scheme account ('lgu_' token family)."""
    return bool(getattr(ctx, "scheme", False) or str(getattr(ctx, "token_prefix", "") or "").startswith("lgu_"))


def caller_token_labels(cfg, ctx) -> dict[str, str]:
    """Map the caller's own token prefixes to their configured labels (never exposing
    other users' labels or plaintext tokens)."""
    out: dict[str, str] = {}
    if not is_scheme_ctx(ctx):
        store = getattr(cfg, "token_store", None)
        if store is not None and hasattr(store, "list_by_group"):
            try:
                for r in store.list_by_group(ctx.group):
                    if r.user == ctx.user and r.prefix and r.label and not str(r.prefix).startswith("lgu_"):
                        out[r.prefix] = r.label
                        if len(r.prefix) >= 8:
                            out.setdefault(r.prefix[:8], r.label)
            except Exception:
                pass
    if getattr(ctx, "token_prefix", "") and getattr(ctx, "label", ""):
        out.setdefault(ctx.token_prefix, ctx.label)
    return out


def scheme_group_name(scheme_cache, cfg=None) -> str:
    """Return the group name assigned to scheme accounts (default 'scheme-users')."""
    g = getattr(getattr(scheme_cache, "settings", None), "group", None)
    if g:
        return str(g)
    g = getattr(getattr(cfg, "scheme", None), "group", None)
    if g:
        return str(g)
    return "scheme-users"


def scheme_display_names(scheme_cache) -> dict[str, str]:
    """Map scheme account_id to AD username from the in-memory scheme cache snapshot."""
    if scheme_cache is None:
        return {}
    out: dict[str, str] = {}
    entries = getattr(scheme_cache, "entries", None) or {}
    for e in entries.values():
        aid = getattr(e, "account_id", "")
        uname = getattr(e, "username", "") or getattr(e, "display_name", "")
        if aid and uname:
            out[str(aid)] = str(uname)
    accounts = getattr(scheme_cache, "accounts", None) or {}
    for aid, acc in accounts.items():
        uname = getattr(acc, "display_name", "") or getattr(acc, "username", "")
        if aid and uname:
            out.setdefault(str(aid), str(uname))
    return out


def model_label(names: "set[str] | None", model: str, requested_model: "str | None") -> str:
    """How a usage row's model is shown to its caller: the name they sent when it was an
    alias, else the served name when they may send it directly, else "other" (an
    alias-only token never learns the canonical name behind its alias; review of a5881e8,
    finding 2; item 14 acceptance)."""
    if names is None:
        return model
    if requested_model and requested_model in names:
        return requested_model
    if model in names:
        return model
    return "other"


def usage_window(
    rows: list[tuple],
    cols: tuple,
    *,
    range_key: str,
    bucket: str,
    now: float,
    source: str,
    partial: bool,
    truncated: bool = False,
    names: "set[str] | None" = None,
    coverage: "dict | None" = None,
    completeness: "str | None" = None,
    since: "int | None" = None,
    until: "int | None" = None,
    token_labels: "dict[str, str] | None" = None,
    extra_notes: "list[str] | None" = None,
    scheme: "bool | None" = None,
) -> dict:
    """rows: UsageDB.WINDOW_COLS tuples (any order; extra trailing columns ignored). Pure.
    `names`: the caller's permitted model names (model_label); None = show served names."""
    step = BUCKETS[bucket]
    if since is None or until is None:
        span = RANGES[range_key]
        until = int(now) + 1  # [since, until): the current second included
        since = until - span
    idx = {c: i for i, c in enumerate(cols)}
    total, by_model, by_label, buckets = _Agg(), {}, {}, {}
    quality = {"reported": 0, "unreported": 0, "unknown": 0}
    err_classes: dict[str, int] = {}
    hm_reqs = [[0] * 24 for _ in range(7)]
    hm_toks = [[0] * 24 for _ in range(7)]
    for t in rows:
        r = {c: t[idx[c]] for c in cols}
        if scheme is not None and str(r.get("token_prefix") or "").startswith("lgu_") != bool(scheme):
            continue
        ts = int(r["ts"])
        if not (since <= ts < until):
            continue
        total.add(r)
        by_model.setdefault(model_label(names, r["model"], r.get("requested_model")), _Agg()).add(r)
        by_label.setdefault(r["token_prefix"] or "", _Agg()).add(r)
        b = _sgt_day_start(ts) if bucket == "day" else (ts - (ts % step))
        buckets.setdefault(b, _Agg()).add(r)
        q = r.get("usage_quality") or "unknown"
        quality[q if q in quality else "unknown"] += 1
        ec = r.get("error_class")
        if ec is None:
            st = int(r["status"] or 0)
            ec = "ok" if 200 <= st < 400 else "unknown"
        if ec != "ok":
            err_classes[ec] = err_classes.get(ec, 0) + 1
        tm = time.gmtime(ts + SGT_OFFSET)
        hm_reqs[tm.tm_wday][tm.tm_hour] += 1
        hm_toks[tm.tm_wday][tm.tm_hour] += int(r["prompt_tokens"] or 0) + int(r["completion_tokens"] or 0)

    def _tok_entry(prefix: str, agg: _Agg) -> dict:
        d = agg.out(with_percentiles=False)
        if token_labels is not None:
            d["label"] = token_labels.get(prefix) or token_labels.get(prefix[:8]) or ""
        return d

    notes = [
        "cached_tokens are part of prompt_tokens, not in addition to them",
        "errors_by_class covers recorded requests in the usage ledger",
        "unreported = the response carried no usage block; unknown = recorded before v0.4.2",
        "ttft_ms is measured from chunk timing on streamed responses only (an estimate)",
    ]
    if extra_notes:
        notes.extend(extra_notes)
    return {
        "range": range_key,
        "bucket": bucket,
        "since": since,
        "until": until,
        "as_of": int(now),
        "timezone": SGT_TZ_NAME,
        "source": source,
        "partial": partial,
        "truncated": truncated,
        "row_limit": ROW_LIMIT,
        "completeness": completeness or ("complete" if not partial else "partial"),
        "coverage": coverage or {},
        "total": total.out(),
        "by_model": {m: a.out() for m, a in sorted(by_model.items())},
        "by_token": {p: _tok_entry(p, a) for p, a in sorted(by_label.items())},
        "buckets": [
            {
                "ts": b,
                **({"date_sgt": _sgt_date_str(b)} if bucket == "day" else {}),
                **a.out(with_percentiles=False),
            }
            for b, a in sorted(buckets.items())
        ],
        "heatmap": {
            "timezone": SGT_TZ_NAME,
            "days": list(WEEKDAYS_SGT),
            "requests": hm_reqs,
            "tokens": hm_toks,
        },
        "errors_by_class": dict(sorted(err_classes.items())),
        "usage_quality": quality,
        "notes": notes,
    }


def group_usage_window(
    rows: list[tuple],
    cols: tuple,
    *,
    group: str,
    range_key: str,
    bucket: str,
    now: float,
    source: str,
    partial: bool,
    truncated: bool = False,
    coverage: "dict | None" = None,
    completeness: "str | None" = None,
    since: "int | None" = None,
    until: "int | None" = None,
    names: "set[str] | None" = None,
    display_names: "dict[str, str] | None" = None,
    scheme_group: "str | None" = None,
    extra_notes: "list[str] | None" = None,
) -> dict:
    """Aggregate group or all-groups usage over [since, until). Pure."""
    step = BUCKETS[bucket]
    if since is None or until is None:
        span = RANGES[range_key]
        until = int(now) + 1
        since = until - span
    idx = {c: i for i, c in enumerate(cols)}
    total = _Agg()
    by_user: dict[tuple[str, str, bool], _Agg] = {}
    by_model: dict[str, _Agg] = {}
    by_day: dict[str, _Agg] = {}
    by_group: dict[str, _Agg] = {}
    by_group_users: dict[str, set[tuple[str, bool]]] = {}
    buckets: dict[int, _Agg] = {}
    quality = {"reported": 0, "unreported": 0, "unknown": 0}
    err_classes: dict[str, int] = {}
    hm_reqs = [[0] * 24 for _ in range(7)]
    hm_toks = [[0] * 24 for _ in range(7)]

    for t in rows:
        r = {c: t[idx[c]] for c in cols}
        ts = int(r["ts"])
        if not (since <= ts < until):
            continue
        g = str(r.get("group") or r.get("grp") or (group if group != "*" else "") or "")
        u = str(r.get("user") or "anonymous")
        pfx = str(r.get("token_prefix") or "")
        is_scheme = pfx.startswith("lgu_")
        raw_m = str(r.get("model") or "unknown")
        m = model_label(names, raw_m, r.get("requested_model")) if names is not None else raw_m
        total.add(r)
        by_user.setdefault((g, u, is_scheme), _Agg()).add(r)
        by_model.setdefault(m, _Agg()).add(r)
        day_str = _sgt_date_str(ts)
        by_day.setdefault(day_str, _Agg()).add(r)
        by_group.setdefault(g, _Agg()).add(r)
        by_group_users.setdefault(g, set()).add((u, is_scheme))
        b = _sgt_day_start(ts) if bucket == "day" else (ts - (ts % step))
        buckets.setdefault(b, _Agg()).add(r)
        q = r.get("usage_quality") or "unknown"
        quality[q if q in quality else "unknown"] += 1
        ec = r.get("error_class")
        if ec is None:
            st = int(r["status"] or 0)
            ec = "ok" if 200 <= st < 400 else "unknown"
        if ec != "ok":
            err_classes[ec] = err_classes.get(ec, 0) + 1
        tm = time.gmtime(ts + SGT_OFFSET)
        hm_reqs[tm.tm_wday][tm.tm_hour] += 1
        hm_toks[tm.tm_wday][tm.tm_hour] += int(r["prompt_tokens"] or 0) + int(r["completion_tokens"] or 0)

    dnames = display_names or {}
    user_list = [
        {
            "group": g,
            "user": u,
            "display_name": (
                (dnames.get(u) or None)
                if (is_scheme and (scheme_group is None or g == scheme_group))
                else None
            ),
            **a.out(),
        }
        for (g, u, is_scheme), a in by_user.items()
    ]
    user_list.sort(key=lambda e: (-e["total_tokens"], -e["requests"], e["group"], e["user"], e["display_name"] or ""))

    group_list = [
        {
            "group": g,
            "active_users": len(by_group_users.get(g, ())),
            **a.out(),
        }
        for g, a in by_group.items()
    ]
    group_list.sort(key=lambda e: (-e["total_tokens"], -e["requests"], e["group"]))

    notes = [
        "cached_tokens are part of prompt_tokens, not in addition to them",
        "errors_by_class covers recorded requests in the usage ledger",
        "unreported = the response carried no usage block; unknown = recorded before v0.4.2",
        "ttft_ms is measured from chunk timing on streamed responses only (an estimate)",
    ]
    if extra_notes:
        notes.extend(extra_notes)

    return {
        "scope": "all" if group == "*" else "group",
        "group": group,
        "range": range_key,
        "bucket": bucket,
        "since": since,
        "until": until,
        "as_of": int(now),
        "timezone": SGT_TZ_NAME,
        "source": source,
        "partial": partial,
        "truncated": truncated,
        "row_limit": ROW_LIMIT,
        "completeness": completeness or ("complete" if not partial else "partial"),
        "coverage": coverage or {},
        "active_users": len(by_user),
        "total": total.out(),
        "by_user": user_list,
        "by_model": {m: a.out() for m, a in sorted(by_model.items())},
        "by_day": [{"date_sgt": d, **a.out()} for d, a in sorted(by_day.items())],
        "by_group": group_list,
        "buckets": [
            {
                "ts": b,
                **({"date_sgt": _sgt_date_str(b)} if bucket == "day" else {}),
                **a.out(with_percentiles=False),
            }
            for b, a in sorted(buckets.items())
        ],
        "heatmap": {
            "timezone": SGT_TZ_NAME,
            "days": list(WEEKDAYS_SGT),
            "requests": hm_reqs,
            "tokens": hm_toks,
        },
        "errors_by_class": dict(sorted(err_classes.items())),
        "usage_quality": quality,
        "notes": notes,
    }


def _csv_cell(val):
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return val
    s = str(val)
    if s and s[0] in _FORMULA_PREFIXES:
        return "'" + s
    return s


def usage_csv(win: dict) -> str:
    """Serialize a caller's usage_window dict as RFC 4180 CSV with formula-injection protection."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    headers = [
        "section", "key", "label", "date_sgt", "ts",
        "requests", "prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens", "errors",
        "latency_p50_ms", "latency_p95_ms", "latency_n",
        "ttft_p50_ms", "ttft_p95_ms", "ttft_n",
        "source", "partial", "truncated", "since", "until", "timezone",
    ]
    writer.writerow(headers)

    def _emit(section: str, key: str, d: dict, *, label: str = "", date_sgt: str = "", ts_val=None) -> None:
        lat = d.get("latency_ms") or {}
        ttft = d.get("ttft_ms") or {}
        p_tok = int(d.get("prompt_tokens") or 0)
        c_tok = int(d.get("completion_tokens") or 0)
        tot_tok = int(d.get("total_tokens") if d.get("total_tokens") is not None else (p_tok + c_tok))
        row = [
            section, key, label, date_sgt, ts_val,
            d.get("requests", 0), p_tok, c_tok, int(d.get("cached_tokens") or 0), tot_tok, d.get("errors", 0),
            lat.get("p50"), lat.get("p95"), lat.get("n"),
            ttft.get("p50"), ttft.get("p95"), ttft.get("n"),
            win.get("source", ""), bool(win.get("partial")), bool(win.get("truncated")),
            win.get("since"), win.get("until"), win.get("timezone", SGT_TZ_NAME),
        ]
        writer.writerow([_csv_cell(x) for x in row])

    _emit("total", "all", win.get("total") or {})
    for m, d in (win.get("by_model") or {}).items():
        _emit("by_model", m, d)
    for p, d in (win.get("by_token") or {}).items():
        _emit("by_token", p, d, label=str(d.get("label") or ""))
    for b in win.get("buckets") or []:
        b_ts = b.get("ts")
        d_sgt = b.get("date_sgt") or (_sgt_date_str(int(b_ts)) if b_ts is not None else "")
        _emit("bucket", str(b_ts or ""), b, date_sgt=d_sgt, ts_val=b_ts)
    for ec, cnt in (win.get("errors_by_class") or {}).items():
        _emit("error_class", ec, {"requests": 0, "errors": cnt})
    for qk, cnt in (win.get("usage_quality") or {}).items():
        _emit("usage_quality", qk, {"requests": cnt, "errors": 0})
    return buf.getvalue()


def group_usage_csv(win: dict) -> str:
    """Serialize a group_usage_window dict as RFC 4180 CSV with formula-injection protection."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    headers = [
        "section", "group", "user", "display_name", "model", "date_sgt", "ts",
        "requests", "prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens", "errors",
        "active_users",
        "latency_p50_ms", "latency_p95_ms", "latency_n",
        "ttft_p50_ms", "ttft_p95_ms", "ttft_n",
        "source", "partial", "truncated", "since", "until", "timezone",
    ]
    writer.writerow(headers)
    grp_default = str(win.get("group") or "")

    def _emit(
        section: str,
        d: dict,
        *,
        group_val: str = grp_default,
        user_val: str = "",
        display_name: str = "",
        model_val: str = "",
        date_sgt: str = "",
        ts_val=None,
        active_users=None,
    ) -> None:
        lat = d.get("latency_ms") or {}
        ttft = d.get("ttft_ms") or {}
        p_tok = int(d.get("prompt_tokens") or 0)
        c_tok = int(d.get("completion_tokens") or 0)
        tot_tok = int(d.get("total_tokens") if d.get("total_tokens") is not None else (p_tok + c_tok))
        row = [
            section, group_val, user_val, display_name, model_val, date_sgt, ts_val,
            d.get("requests", 0), p_tok, c_tok, int(d.get("cached_tokens") or 0), tot_tok, d.get("errors", 0),
            active_users,
            lat.get("p50"), lat.get("p95"), lat.get("n"),
            ttft.get("p50"), ttft.get("p95"), ttft.get("n"),
            win.get("source", ""), bool(win.get("partial")), bool(win.get("truncated")),
            win.get("since"), win.get("until"), win.get("timezone", SGT_TZ_NAME),
        ]
        writer.writerow([_csv_cell(x) for x in row])

    _emit("total", win.get("total") or {}, active_users=win.get("active_users", 0))
    for g in win.get("by_group") or []:
        _emit("by_group", g, group_val=str(g.get("group") or ""), active_users=g.get("active_users", 0))
    for u in win.get("by_user") or []:
        _emit(
            "by_user",
            u,
            group_val=str(u.get("group") or grp_default),
            user_val=str(u.get("user") or ""),
            display_name=str(u.get("display_name") or ""),
        )
    for m, d in (win.get("by_model") or {}).items():
        _emit("by_model", d, model_val=m)
    for day in win.get("by_day") or []:
        _emit("by_day", day, date_sgt=str(day.get("date_sgt") or ""))
    for b in win.get("buckets") or []:
        b_ts = b.get("ts")
        d_sgt = b.get("date_sgt") or (_sgt_date_str(int(b_ts)) if b_ts is not None else "")
        _emit("bucket", b, date_sgt=d_sgt, ts_val=b_ts)
    for ec, cnt in (win.get("errors_by_class") or {}).items():
        _emit("error_class", {"requests": 0, "errors": cnt}, model_val=ec)
    for qk, cnt in (win.get("usage_quality") or {}).items():
        _emit("usage_quality", {"requests": cnt, "errors": 0}, model_val=qk)
    return buf.getvalue()



# ----------------------------------------------------------------- status view
_LIVE = ("ready", "pending", "booting", "starting")


def status_view(cfg, registry, ctx, *, now: float | None = None) -> dict:
    """The models the caller can use, resolved the way routing resolves them (group
    aliases one hop; `models` bootable, `routed_models` route-only; consented sharing
    partners' workers count), each with the registry snapshot's state. Superadmins see
    every served model. Per-token allow-lists apply. No refresh, no SSH."""
    now = time.time() if now is None else now
    group = getattr(cfg, "groups", {}).get(ctx.group)
    superadmin = bool(getattr(ctx, "is_superadmin", False))
    allowed = set(getattr(ctx, "allowed_models", ()) or ())
    accept = cfg.shared_worker_groups(ctx.group) if callable(getattr(cfg, "shared_worker_groups", None)) else {ctx.group}
    if group is not None:
        accept = set(accept) | {ctx.group}
    cache = dict(getattr(registry, "_cache", {}) or {})
    age = registry.snapshot_age() if hasattr(registry, "snapshot_age") else None
    ttl = float(getattr(cfg, "registry_cache_seconds", 5) or 5)
    stale = age is None or age > 6 * ttl
    inflight_by_jid = dict(getattr(registry, "_inflight", {}) or {})
    # exactly routing's scope: the caller's group plus consented partners; superadmins and
    # callers whose group has no spec are unscoped, like find_ready's `shared`
    scope = None if (superadmin or group is None) else set(accept)

    # what the caller may ask for: (name the client sends, served name, how)
    entries: list[tuple[str, str, str]] = []
    if superadmin or group is None:
        for spec in cfg.models.values():
            entries.append((spec.served_name, spec.served_name, "launch-if-none"))
        if group is not None:
            for alias, target in group.aliases.items():
                if target:
                    entries.append((alias, target, "alias"))
    else:
        for served in group.models:
            entries.append((served, served, "launch-if-none"))
        for served in group.routed_models:
            entries.append((served, served, "route-only"))
        for alias, target in group.aliases.items():
            if target:
                entries.append((alias, target, "route-only" if target in group.routed_models else "launch-if-none"))
    seen, out = set(), []
    for name, served, how in entries:
        if name in seen or (allowed and name not in allowed):
            continue
        seen.add(name)
        # ready = what routing would route to RIGHT NOW (same selector, no refresh, no
        # confirmation scheduled); booting = live, not yet routable, in the same scope
        ready = registry.select_candidates(cache, served, scope, schedule=False)
        booting = [w for w in cache.values() if w.served_model_name == served and w.state in _LIVE
                   and w not in ready and (not scope or w.group in scope)]
        if stale:
            state = "unknown"
        elif ready:
            state = "ready"
        elif booting:
            state = "booting"
        elif how == "route-only":
            state = "unavailable"          # served by a provider; nobody here may boot it
        else:
            state = "cold"                 # boots on the next generation request
        gw_inflight = sum(inflight_by_jid.get(w.jobid.split(".")[0], 0) for w in ready)
        # the canonical name behind an alias is shown to superadmins only (an alias-only
        # token must not learn it: item 14 acceptance)
        out.append({"id": name, "served": served if (superadmin and name != served) else None,
                    "boot": how, "state": state, "ready_workers": len(ready),
                    "booting_workers": len(booting), "gateway_inflight": gw_inflight})
    return {"as_of": int(now), "snapshot_age_s": age, "stale": stale,
            "models": sorted(out, key=lambda e: e["id"]),
            "notes": ["state is the registry snapshot's; cold = boots on a generation request, not an outage",
                      "gateway_inflight counts requests this gateway has open to those workers, not an engine queue"]}
