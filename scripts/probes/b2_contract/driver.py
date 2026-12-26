#!/usr/bin/env python3
"""B2.0 engine contract probe: what ONE keyed engine does with request ids, priorities,
cancellation and completion on every generation route the gateway exposes
(/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages).

Runs inside the isolated test job (b2c.pbs) against one engine on this node that the
production launch code started with a SINGLE running slot, so queued requests are ordered
by the engine and the order is observable. Synthetic prompts only; never the gateway, a
production worker or the registry. The worker key is read from the job's header file and is
never printed or written (every recorded string is scrubbed of it).

Python 3.6 compatible (the node's python3). Env:
  T_HOST T_PORT T_HDR (curl header file "Authorization: Bearer ...") T_ARM
  T_FAMILY (sglang|vllm) T_MODEL (served name) T_OUT (results json)
  T_BLOCK_S (target blocker length, default 8)

Ordering rounds: a long "blocker" holds the slot; request A is queued, then request B 0.5 s
later; whichever streams its first token first was scheduled first. Two rounds per mechanism
(A=0,B=30 then A=30,B=0) separate higher-first, lower-first and ignored (FIFO).
"""
import base64
import http.client
import json
import os
import secrets
import socket
import struct
import threading
import time
import zlib

HOST = os.environ.get("T_HOST", "127.0.0.1")
PORT = int(os.environ.get("T_PORT", "0"))
ARM = os.environ.get("T_ARM", "arm")
FAMILY = os.environ.get("T_FAMILY", "sglang")
MODEL = os.environ.get("T_MODEL", "b2c-probe")
OUT = os.environ.get("T_OUT", "results.json")
BLOCK_S = float(os.environ.get("T_BLOCK_S", "8"))
JOIN_S = 180
LO, HI = 0, 30

_line = open(os.environ["T_HDR"]).read().strip()
_name, _, _value = _line.partition(":")
AUTH = {_name.strip(): _value.strip()}
KEY = _value.strip().split()[-1] if _value.strip() else ""

ROUTES = {"chat": "/v1/chat/completions", "completions": "/v1/completions",
          "responses": "/v1/responses", "messages": "/v1/messages"}
if FAMILY == "sglang":
    ID_MECHS = {"chat": [("hdr", "x-override-rid"), ("body", "rid")],
                "completions": [("hdr", "x-override-rid"), ("body", "rid")],
                "responses": [("hdr", "x-override-rid"), ("body", "request_id")],
                "messages": [("hdr", "x-override-rid"), ("body", "rid")]}
    PRIO_MECHS = [("hdr", "x-override-priority"), ("body", "priority")]
    METRIC_RUN, METRIC_WAIT = "sglang:num_running_reqs", "sglang:num_queue_reqs"
else:
    ID_MECHS = {r: [("hdr", "X-Request-Id"), ("body", "request_id")] for r in ROUTES}
    PRIO_MECHS = [("hdr", "X-Vllm-Priority"), ("body", "priority")]
    METRIC_RUN, METRIC_WAIT = "vllm:num_requests_running", "vllm:num_requests_waiting"

R = {"arm": ARM, "family": FAMILY, "model": MODEL, "lo_hi": [LO, HI]}
BLOCK_TOKENS = 1500
MSG_IGNORE_EOS = False                           # set by inventory(): does /v1/messages accept it


def scrub(x):
    """Every string that is recorded passes through here: the key never reaches a file."""
    if isinstance(x, str):
        return x.replace(KEY, "<key>") if KEY else x
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def new_id(tag):
    return "b2c" + tag + secrets.token_hex(12)      # fixed length per tag


def png_b64(rgb=(220, 20, 20), size=64):
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


IMAGE = png_b64()
SHORT = "Say hello in five words."
LONG = "Write the numbers from 1 to 5000, separated by spaces."


def body(route, max_tokens, prompt=SHORT, stream=True, long=False, image=False):
    if route == "chat":
        content = prompt if not image else [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + IMAGE}}]
        b = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
             "messages": [{"role": "user", "content": content}]}
    elif route == "completions":
        b = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0, "prompt": prompt}
    elif route == "responses":
        b = {"model": MODEL, "max_output_tokens": max_tokens, "temperature": 0, "input": prompt}
    else:
        content = prompt if not image else [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}},
            {"type": "text", "text": prompt}]
        b = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
             "messages": [{"role": "user", "content": content}]}
    b["stream"] = stream
    if stream and route in ("chat", "completions"):
        b["stream_options"] = {"include_usage": True}
    if long:
        b["ignore_eos"] = True
    return b


def call(method, path, payload=None, headers=None, key=True, timeout=60):
    h = {"Content-Type": "application/json"}
    if key:
        h.update(AUTH)
    h.update(headers or {})
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        c.request(method, path, body=None if payload is None else json.dumps(payload), headers=h)
        r = c.getresponse()
        data = r.read()
        return r.status, data, {k.lower(): v for k, v in r.getheaders()}
    except Exception as e:                       # recorded, never raised
        return None, repr(e).encode(), {}
    finally:
        c.close()


def _text_of(ev):
    t = ev.get("type") or ""
    if t == "content_block_delta":
        d = ev.get("delta") or {}
        return (d.get("text") or "") + (d.get("thinking") or "")
    if t.startswith("response.") and t.endswith(".delta"):
        d = ev.get("delta")
        return d if isinstance(d, str) else ""
    out = ""
    for ch in ev.get("choices") or []:
        d = ch.get("delta") or {}
        for k in ("content", "reasoning_content", "reasoning"):
            if isinstance(d.get(k), str):
                out += d[k]
        if isinstance(ch.get("text"), str):
            out += ch["text"]
    return out


class Stream(threading.Thread):
    """One request. Streaming: SSE of any of the four formats; non-streaming: one JSON."""

    def __init__(self, label, route, payload, headers=None):
        threading.Thread.__init__(self)
        self.daemon = True
        self.label, self.route, self.payload, self.headers = label, route, payload, dict(headers or {})
        self.stream = bool(payload.get("stream"))
        self.t0 = self.t_first = self.t_end = None
        self.status = self.error = self.finish = None
        self.ids, self.text, self.events = [], "", 0
        self.done = self.usage = self.closed_by_client = False
        self.rid_header = None
        self.conn = self.sock = None

    def close(self):
        """Client disconnect: shut the socket down under the reader. The socket is kept from
        request time: http.client drops conn.sock at getresponse() when the response will close."""
        self.closed_by_client = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass

    def _note_id(self, v):
        if isinstance(v, str) and v and v not in self.ids:
            self.ids.append(v)

    def _event(self, ev):
        self.events += 1
        t = ev.get("type") or ""
        self._note_id(ev.get("id"))
        if t == "message_start":
            self._note_id((ev.get("message") or {}).get("id"))
        if t in ("response.created", "response.in_progress", "response.completed", "response.incomplete"):
            resp = ev.get("response") or {}
            self._note_id(resp.get("id"))
            if t in ("response.completed", "response.incomplete"):
                self.done = True
                self.finish = ((resp.get("incomplete_details") or {}).get("reason")
                               or resp.get("status") or self.finish)
                self.usage = self.usage or bool(resp.get("usage"))
        if t == "message_delta":
            self.finish = (ev.get("delta") or {}).get("stop_reason") or self.finish
            self.usage = self.usage or bool(ev.get("usage"))
        if t == "message_stop":
            self.done = True
        for ch in ev.get("choices") or []:
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]
        if ev.get("usage"):
            self.usage = True
        txt = _text_of(ev)
        if txt:
            if self.t_first is None:
                self.t_first = time.monotonic()
            if len(self.text) < 300:
                self.text += txt

    def _whole(self, d):
        self._note_id(d.get("id"))
        self.usage = bool(d.get("usage"))
        if self.route == "messages":
            self.finish = d.get("stop_reason")
            self.text = "".join(c.get("text") or "" for c in d.get("content") or [])[:300]
        elif self.route == "responses":
            self.finish = (d.get("incomplete_details") or {}).get("reason") or d.get("status")
            parts = []
            for o in d.get("output") or []:
                for c in o.get("content") or []:
                    if isinstance(c.get("text"), str):
                        parts.append(c["text"])
            self.text = "".join(parts)[:300]
        else:
            ch = (d.get("choices") or [{}])[0]
            self.finish = ch.get("finish_reason")
            self.text = ((ch.get("message") or {}).get("content") or ch.get("text") or "")[:300]
            R.setdefault("_n_choices", {})[self.label] = len(d.get("choices") or [])
        self.done = True
        if self.text:
            self.t_first = time.monotonic()

    def run(self):
        try:
            h = {"Content-Type": "application/json"}
            h.update(AUTH)
            h.update(self.headers)
            self.conn = http.client.HTTPConnection(HOST, PORT, timeout=JOIN_S)
            self.t0 = time.monotonic()
            self.conn.request("POST", ROUTES[self.route], body=json.dumps(self.payload), headers=h)
            self.sock = self.conn.sock
            r = self.conn.getresponse()
            self.status = r.status
            self.rid_header = r.getheader("x-request-id")
            if r.status != 200:
                self.error = r.read()[:300].decode("utf-8", "replace")
            elif not self.stream:
                self._whole(json.loads(r.read()))
            else:
                while True:
                    line = r.readline()
                    if not line:
                        break
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        self.done = True
                        continue
                    try:
                        ev = json.loads(payload.decode("utf-8", "replace"))
                    except ValueError:
                        continue
                    if isinstance(ev, dict):
                        if ev.get("error") or ev.get("type") == "error":
                            self.error = json.dumps(ev)[:300]
                        self._event(ev)
        except Exception as e:                   # recorded, never raised
            self.error = repr(e)[:300]
        finally:
            self.t_end = time.monotonic()
            try:
                self.conn.close()
            except Exception:
                pass

    def summary(self, ref=None):
        def rel(t):
            return None if (t is None or ref is None) else round(t - ref, 3)
        return scrub({"label": self.label, "route": self.route, "status": self.status,
                      "error": self.error, "finish": self.finish, "done": self.done,
                      "usage": self.usage, "events": self.events, "ids": self.ids[:4],
                      "x_request_id": self.rid_header, "closed_by_client": self.closed_by_client,
                      "ttft_s": None if (self.t_first is None or self.t0 is None) else round(self.t_first - self.t0, 3),
                      "duration_s": None if (self.t_end is None or self.t0 is None) else round(self.t_end - self.t0, 3),
                      "first_rel_s": rel(self.t_first), "end_rel_s": rel(self.t_end),
                      "text": self.text[:80]})


def run_all(streams):
    for s in streams:
        s.join(JOIN_S)


def wait_first(s, limit=120):
    t = time.monotonic()
    while s.t_first is None and s.t_end is None and time.monotonic() - t < limit:
        time.sleep(0.02)
    return s.t_first is not None


def metrics():
    st, data, _ = call("GET", "/metrics", key=False, timeout=10)
    if st != 200:
        return {"status": st}
    run = wait = 0.0
    seen = False
    for ln in data.decode("utf-8", "replace").splitlines():
        if ln.startswith("#"):
            continue
        name = ln.split("{")[0].split(" ")[0]
        try:
            val = float(ln.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        if name == METRIC_RUN:
            run += val
            seen = True
        elif name == METRIC_WAIT:
            wait += val
    return {"status": 200, "running": run if seen else None, "waiting": wait if seen else None}


def blocker(label, headers=None, extra=None, stream=True):
    b = body("chat", BLOCK_TOKENS, LONG, stream=stream, long=True)
    b.update(extra or {})
    return Stream(label + "-blocker", "chat", b, headers)


def spec_stream(label, route, mech=None, value=None, image=False, max_tokens=12):
    b = body(route, max_tokens, "What colour is this image? One word." if image else SHORT, image=image)
    h = {}
    if mech is not None:
        where, name = mech
        if where == "hdr":
            h[name] = str(value)
        else:
            b[name] = value
    return Stream(label, route, b, h)


def order_round(label, a, b, gap=0.5):
    blk = blocker(label)
    blk.start()
    if not wait_first(blk):
        blk.join(JOIN_S)
        return {"valid": False, "why": "blocker produced no token", "blocker": blk.summary()}
    a.start()
    time.sleep(gap)
    b.start()
    run_all([blk, a, b])
    ref = blk.t_end
    first = None
    if a.t_first is not None and (b.t_first is None or a.t_first < b.t_first):
        first = "a"
    elif b.t_first is not None:
        first = "b"
    # a and b must both have waited for the blocker, or the round shows nothing about order
    queued = all(x.t_first is not None and ref is not None and x.t_first >= ref - 0.25 for x in (a, b))
    ok = a.status == 200 and b.status == 200
    return {"valid": bool(queued and ok and first), "first": first, "queued": queued,
            "statuses": [a.status, b.status],
            "blocker": blk.summary(ref), "a": a.summary(ref), "b": b.summary(ref)}


def direction(r1, r2):
    """r1: a=LO then b=HI; r2: a=HI then b=LO."""
    if not (r1.get("valid") and r2.get("valid")):
        bad = [s for r in (r1, r2) for s in r.get("statuses", []) if s != 200]
        return "rejected:%s" % bad[0] if bad else "inconclusive"
    f = (r1["first"], r2["first"])
    return {("b", "a"): "higher_first", ("a", "b"): "lower_first",
            ("a", "a"): "ignored_fifo", ("b", "b"): "anomalous"}[f]


def priority_matrix():
    out = {}
    for route in ROUTES:
        for mech in PRIO_MECHS:
            k = "%s/%s:%s" % (route, mech[0], mech[1])
            r1 = order_round(k + "#1", spec_stream("a-lo", route, mech, LO), spec_stream("b-hi", route, mech, HI))
            r2 = order_round(k + "#2", spec_stream("a-hi", route, mech, HI), spec_stream("b-lo", route, mech, LO))
            out[k] = {"verdict": direction(r1, r2), "round1": r1, "round2": r2}
    mech = ("body", "priority")
    k = "chat-image/body:priority"
    r1 = order_round(k + "#1", spec_stream("a-lo", "chat", mech, LO, image=True),
                     spec_stream("b-hi", "chat", mech, HI, image=True), gap=1.0)
    r2 = order_round(k + "#2", spec_stream("a-hi", "chat", mech, HI, image=True),
                     spec_stream("b-lo", "chat", mech, LO, image=True), gap=1.0)
    out[k] = {"verdict": direction(r1, r2), "round1": r1, "round2": r2}
    return out


def neutral_rounds():
    """Requests that carry NO priority: does each route land at the same default?"""
    out = {}
    for route in ("responses", "messages", "completions"):
        r = order_round("neutral-" + route, spec_stream("a-" + route, route), spec_stream("b-chat", "chat"))
        out["%s_then_chat" % route] = {"first": r.get("first"), "valid": r.get("valid"), "round": r}
    tie = 20 if FAMILY == "sglang" else 5
    mech = ("body", "priority")
    r = order_round("tie", spec_stream("a-tie", "chat", mech, tie), spec_stream("b-tie", "chat", mech, tie))
    out["tie_chat_body"] = {"value": tie, "first": r.get("first"), "valid": r.get("valid"), "round": r}
    return out


def preempt_round(label, value):
    blk = blocker(label)
    blk.start()
    if not wait_first(blk):
        blk.join(JOIN_S)
        return {"valid": False, "why": "blocker produced no token"}
    time.sleep(0.5)
    x = spec_stream(label + "-arrival", "chat", ("body", "priority"), value)
    x.start()
    run_all([blk, x])
    pre = x.t_first is not None and blk.t_end is not None and x.t_first < blk.t_end - 0.5
    return {"valid": x.status == 200, "value": value, "arrival_started_before_blocker_end": pre,
            "blocker": blk.summary(x.t0), "arrival": x.summary(x.t0)}


def preemption():
    if FAMILY == "sglang":
        return {"above_threshold": preempt_round("pre100", 100), "below_threshold": preempt_round("pre60", 60)}
    return {"strong_lower_value": preempt_round("pre-100", -100), "strong_higher_value": preempt_round("pre100", 100)}


def id_matrix():
    out = {}
    for route, mechs in ID_MECHS.items():
        for where, name in mechs:
            rid = new_id("id")
            s = spec_stream("id-%s-%s" % (route, name), route, (where, name), rid)
            s.start()
            s.join(JOIN_S)
            sm = s.summary()
            echoed = any(rid in v for v in s.ids) or (s.rid_header is not None and rid in s.rid_header)
            out["%s/%s:%s" % (route, where, name)] = {"status": s.status, "echoed": echoed,
                                                     "ids": sm["ids"], "x_request_id": sm["x_request_id"],
                                                     "error": sm["error"]}
    # both carriers at once, different values: which one does the engine use?
    (hw, hn), (bw, bn) = ID_MECHS["chat"]
    hid, bid = new_id("hd"), new_id("bd")
    p, h = body("chat", 12), {hn: hid}
    p[bn] = bid
    s = Stream("id-chat-both", "chat", p, h)
    s.start()
    s.join(JOIN_S)
    seen = " ".join(s.ids + [s.rid_header or ""])
    out["chat/header_vs_body"] = {"status": s.status, "header_wins": hid in seen, "body_wins": bid in seen,
                                  "error": scrub(s.error)}
    return out


def best_chat_id_mech(ids):
    for where, name in ID_MECHS["chat"]:
        if (ids.get("chat/%s:%s" % (where, name)) or {}).get("echoed"):
            return (where, name)
    return ID_MECHS["chat"][0]


def with_id(mech, rid, payload, headers):
    where, name = mech
    if where == "hdr":
        headers[name] = rid
    else:
        payload[name] = rid


def cancellation(ids):
    out = {}
    step = max(0.15 * BLOCK_S, 0.3)              # every wait below is a fraction of the blocker
    # C1: client disconnect mid-stream frees the slot (a queued request starts promptly)
    blk = blocker("c1")
    blk.start()
    wait_first(blk)
    q = spec_stream("c1-queued", "chat")
    q.start()
    time.sleep(step)
    t_close = time.monotonic()
    elapsed = t_close - (blk.t_first or t_close)
    blk.close()
    run_all([blk, q])
    time.sleep(1.0)
    out["stream_disconnect"] = {"queued_started_after_close_s": None if q.t_first is None else round(q.t_first - t_close, 3),
                                "blocker_remaining_est_s": round(max(BLOCK_S - elapsed, 0), 1),
                                "metrics_after": metrics(), "queued": q.summary(t_close)}
    # C2: the same for a NON-streaming request (no token to wait for: fixed fractions)
    nb = blocker("c2", stream=False)
    nb.start()
    time.sleep(step)
    q = spec_stream("c2-queued", "chat")
    q.start()
    time.sleep(step)
    t_close = time.monotonic()
    nb.close()
    run_all([nb, q])
    time.sleep(1.0)
    out["nonstream_disconnect"] = {"queued_started_after_close_s": None if q.t_first is None else round(q.t_first - t_close, 3),
                                   "blocker_remaining_est_s": round(max(BLOCK_S - 2 * step, 0), 1),
                                   "metrics_after": metrics(), "queued": q.summary(t_close)}
    mech = best_chat_id_mech(ids)
    # C3: duplicate request id (a queued request reuses the running one's id)
    rid = new_id("dp")
    p, h = body("chat", BLOCK_TOKENS, LONG, long=True), {}
    with_id(mech, rid, p, h)
    b1 = Stream("dup-running", "chat", p, h)
    b1.start()
    wait_first(b1)
    p2, h2 = body("chat", 12), {}
    with_id(mech, rid, p2, h2)
    b2 = Stream("dup-queued", "chat", p2, h2)
    b2.start()
    run_all([b1, b2])
    out["duplicate_id"] = {"mechanism": "%s:%s" % mech, "running": b1.summary(), "queued": b2.summary(),
                           "metrics_after": metrics()}
    if FAMILY == "sglang":
        # C4: abort by id on chat (best mechanism) and on messages (header)
        for route, m in (("chat", mech), ("messages", ("hdr", "x-override-rid"))):
            rid = new_id("ab")
            if route == "chat":
                p, h = body("chat", BLOCK_TOKENS, LONG, long=True), {}
            else:
                p, h = body("messages", BLOCK_TOKENS, "Write a very long story about a lighthouse keeper.",
                            long=MSG_IGNORE_EOS), {}
            with_id(m, rid, p, h)
            s = Stream("abort-" + route, route, p, h)
            s.start()
            wait_first(s)
            q = spec_stream("abort-%s-queued" % route, "chat")
            q.start()
            time.sleep(step)
            t_abort = time.monotonic()
            st, data, _ = call("POST", "/abort_request", {"rid": rid})
            run_all([s, q])
            out["abort_by_id_" + route] = {"mechanism": "%s:%s" % m, "abort_status": st,
                                           "stream_ended_after_abort_s": None if s.t_end is None else round(s.t_end - t_abort, 3),
                                           "queued_started_after_abort_s": None if q.t_first is None else round(q.t_first - t_abort, 3),
                                           "stream": s.summary(t_abort)}
        # C5: prefix matching (aborting X also aborts a queued X+"z"?)
        base = new_id("px")
        p, h = body("chat", BLOCK_TOKENS, LONG, long=True), {}
        with_id(mech, base, p, h)
        s1 = Stream("prefix-base", "chat", p, h)
        p2, h2 = body("chat", BLOCK_TOKENS, LONG, long=True), {}
        with_id(mech, base + "z", p2, h2)
        s2 = Stream("prefix-longer", "chat", p2, h2)
        s1.start()
        wait_first(s1)
        s2.start()
        time.sleep(step)
        t_abort = time.monotonic()
        st, _, _ = call("POST", "/abort_request", {"rid": base})
        run_all([s1, s2])
        out["abort_prefix"] = {"abort_status": st, "longer_id_also_aborted": s2.t_first is None and s2.t_end is not None,
                               "base": s1.summary(t_abort), "longer": s2.summary(t_abort)}
        st, _, _ = call("POST", "/abort_request", {"rid": new_id("uk")})
        out["abort_unknown_id_status"] = st
    else:
        st, _, _ = call("POST", "/abort_requests", {"request_ids": [new_id("uk")]})
        out["abort_requests_route_status"] = st
        st, _, _ = call("POST", "/v1/responses/%s/cancel" % new_id("uk"))
        out["responses_cancel_unknown_status"] = st
    return out


def completion_evidence():
    out = {}
    for route in ROUTES:
        for stream in (True, False):
            s = Stream("done-%s-%s" % (route, "stream" if stream else "whole"), route,
                       body(route, 12, stream=stream))
            s.start()
            s.join(JOIN_S)
            sm = s.summary()
            out["%s/%s" % (route, "stream" if stream else "whole")] = {
                k: sm[k] for k in ("status", "finish", "done", "usage", "events", "error", "text")}
    out["metrics_idle"] = metrics()
    return out


def inventory():
    global MSG_IGNORE_EOS
    out = {}
    for name, method, path, payload, key in [
            ("health_no_key", "GET", "/health", None, False),
            ("models_no_key", "GET", "/v1/models", None, False),
            ("models_key", "GET", "/v1/models", None, True),
            ("metrics_no_key", "GET", "/metrics", None, False),
            ("count_tokens", "POST", "/v1/messages/count_tokens",
             {"model": MODEL, "messages": [{"role": "user", "content": SHORT}]}, True),
            ("embeddings", "POST", "/v1/embeddings", {"model": MODEL, "input": SHORT}, True)]:
        st, data, _ = call(method, path, payload, key=key)
        out[name] = st
    for label, route in (("image_chat", "chat"), ("image_messages", "messages")):
        s = Stream(label, route, body(route, 12, "What colour is this image? One word.", stream=False, image=True))
        s.start()
        s.join(JOIN_S)
        out[label] = {"status": s.status, "text": scrub(s.text[:40]), "error": scrub(s.error)}
    s = Stream("messages_ignore_eos", "messages", body("messages", 8, stream=False, long=True))
    s.start()
    s.join(JOIN_S)
    MSG_IGNORE_EOS = s.status == 200
    out["messages_ignore_eos"] = s.status
    b = body("chat", 8, stream=False)
    b["n"] = 2
    s = Stream("n2", "chat", b)
    s.start()
    s.join(JOIN_S)
    out["chat_n2"] = {"status": s.status, "choices": R.get("_n_choices", {}).get("n2"), "error": scrub(s.error)}
    bad = {}
    for label, where, name, value in [("body_string", "body", "priority", "high"),
                                      ("body_float", "body", "priority", 2.5),
                                      ("body_huge", "body", "priority", 10 ** 12),
                                      ("body_negative", "body", "priority", -5),
                                      ("header_string", "hdr", PRIO_MECHS[0][1], "abc"),
                                      ("header_float", "hdr", PRIO_MECHS[0][1], "2.5")]:
        p, h = body("chat", 4, stream=False), {}
        if where == "hdr":
            h[name] = str(value)
        else:
            p[name] = value
        st, data, _ = call("POST", ROUTES["chat"], p, h)
        bad[label] = {"status": st, "body": scrub(data[:120].decode("utf-8", "replace")) if st != 200 else ""}
    out["malformed_priority"] = bad
    return out


def calibrate():
    global BLOCK_TOKENS
    s = Stream("calibrate", "chat", body("chat", 400, LONG, long=True))
    s.start()
    s.join(JOIN_S)
    if s.t_first is None or s.t_end is None or s.t_end - s.t_first <= 0:
        return {"ok": False, "status": s.status, "error": scrub(s.error)}
    rate = 400.0 / (s.t_end - s.t_first)
    BLOCK_TOKENS = int(min(max(rate * BLOCK_S, 500), 12000))
    return {"ok": True, "tokens_per_s": round(rate, 1), "blocker_tokens": BLOCK_TOKENS}


def main():
    t0 = time.monotonic()
    for name, fn in (("inventory", inventory), ("calibration", calibrate), ("ids", id_matrix),
                     ("completion", completion_evidence), ("priority", priority_matrix),
                     ("neutral", neutral_rounds), ("preemption", preemption)):
        t = time.monotonic()
        try:
            R[name] = fn()
        except Exception as e:                   # one section failing never hides the others
            R[name] = {"section_error": repr(e)[:300]}
        print("[%s] %s done in %.0fs" % (ARM, name, time.monotonic() - t), flush=True)
    try:
        R["cancellation"] = cancellation(R.get("ids") or {})
    except Exception as e:
        R["cancellation"] = {"section_error": repr(e)[:300]}
    R.pop("_n_choices", None)
    R["elapsed_s"] = round(time.monotonic() - t0, 1)
    R["summary"] = summarize(R)
    with open(OUT, "w") as f:
        json.dump(scrub(R), f, indent=1)
    print(json.dumps(scrub(R["summary"]), indent=1))


def summarize(r):
    s = {"priority": {k: v.get("verdict") for k, v in (r.get("priority") or {}).items() if isinstance(v, dict)},
         "ids_echoed": {k: (v.get("echoed") if "echoed" in v else
                            "header" if v.get("header_wins") else "body" if v.get("body_wins") else None)
                        for k, v in (r.get("ids") or {}).items() if isinstance(v, dict)},
         "neutral_first": {k: v.get("first") for k, v in (r.get("neutral") or {}).items() if isinstance(v, dict)},
         "preemption": {k: v.get("arrival_started_before_blocker_end")
                        for k, v in (r.get("preemption") or {}).items() if isinstance(v, dict)},
         "completion": {k: [v.get("status"), v.get("finish"), v.get("done"), v.get("usage")]
                        for k, v in (r.get("completion") or {}).items() if isinstance(v, dict) and "finish" in v}}
    c = r.get("cancellation") or {}
    s["cancellation"] = {k: (v.get("queued_started_after_close_s") if "queued_started_after_close_s" in v else
                             v.get("queued_started_after_abort_s") if "queued_started_after_abort_s" in v else
                             v.get("longer_id_also_aborted") if "longer_id_also_aborted" in v else
                             [v.get("running", {}).get("status"), v.get("queued", {}).get("status")])
                         if isinstance(v, dict) else v for k, v in c.items()}
    inv = r.get("inventory") or {}
    s["inventory"] = {k: (v.get("status") if isinstance(v, dict) and "status" in v else v)
                      for k, v in inv.items() if k != "malformed_priority"}
    s["malformed_priority"] = {k: v.get("status") for k, v in (inv.get("malformed_priority") or {}).items()}
    s["calibration"] = r.get("calibration")
    return s


if __name__ == "__main__":
    main()
