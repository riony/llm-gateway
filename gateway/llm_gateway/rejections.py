"""Confirmed pre-inference rejections (scoring policy change recommended by the 2026-10-30 review).

A request the engine refused before it reached its scheduler cost no inference, so request
priority charges it nothing: no prompt estimate, no persisted estimate. It stays in the usage
ledger and the error statistics exactly as before (status 400, `client_error`, unreported) and
is counted on its own (`rejected_pre_inference`, `rejected_waived_tokens` in /health).

Only a refusal whose path was confirmed in the engine's source is listed. Everything else that
reports no usage is still estimated: other 4xx answers (an engine can raise a 400 after its
scheduler produced output), 5xx, cancellations (499), broken streams, and the same message
arriving any other way (an SSE error event after HTTP 200, a different route or backend).

SGLang, confirmed 2026-10-30 from the source of every image the models' TOMLs name that the
cluster1 head can read: 0.5.14, 0.5.15.post1, 0.5.18 and three dev builds (source and checksums in
ci-local/evidence/sglang-0518-rejection-path-20261030, "The other SGLang images"):

  * TokenizerManager._validate_one_request raises ValueError with one of the two messages below
    inside _tokenize_one_request, which runs before _send_one_request hands the request to the
    scheduler (on the glm-5.3 worker: context_length 503040, allow_auto_truncate False);
  * OpenAIServingChat starts the generator before any response is sent (streamed: the first
    chunk is awaited before HTTP 200) and answers that ValueError with create_error_response:
    HTTP 400, {"object": "error", "message": ..., "type": "BadRequestError", "param": null,
    "code": 400};
  * the scheduler's own length check says something else ("Input length (...) exceeds the
    maximum allowed length ...") and is not listed.

The gateway cannot see which image a worker runs (a node-local image is preferred when present),
so this applies to every SGLang worker. A new SGLang image gets the same source check before it
serves a model; a new engine or route is listed only after that check.
"""
from __future__ import annotations

import json
import re

ROUTES = ("v1/chat/completions",)

# backend -> (label, message) pairs; a message must match in full.
SIGNATURES = {
    "sglang": (
        ("context_length", re.compile(
            r"The input \(\d+ tokens\) is longer than the model's context length \(\d+ tokens\)\.")),
        ("context_length_total", re.compile(
            r"Requested token count exceeds the model's maximum context length of \d+ tokens\. "
            r"You requested a total of \d+ tokens: \d+ tokens from the input messages and \d+ "
            r"tokens for the completion\. Please reduce the number of tokens in the input "
            r"messages or the completion to fit within the limit\.")),
    ),
}


def confirmed(backend: str, path: str, status: int, body: bytes | None) -> str | None:
    """The signature's label if this answer is a confirmed pre-inference rejection, else None.
    `body` is the whole upstream response (None when it was streamed or not kept in full)."""
    sigs = SIGNATURES.get(backend or "")
    if not sigs or path not in ROUTES or status != 400 or not body:
        return None
    try:
        d = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict) or set(d) != {"object", "message", "type", "param", "code"}:
        return None
    if d["object"] != "error" or d["type"] != "BadRequestError" or d["code"] != 400 \
            or d["param"] is not None or not isinstance(d["message"], str):
        return None
    for label, pattern in sigs:
        if pattern.fullmatch(d["message"]):
            return label
    return None
