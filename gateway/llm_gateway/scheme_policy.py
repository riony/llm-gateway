"""Phase B slice B2.2: which requests a free-scheme account may send (docs/B2_PRIORITY.md
section 1, owner-approved 2026-10-22). Checked before any slot, boot or dispatch; legacy tenants
and course-101 never reach it.

  * a model opens generation routes to the scheme in its TOML ([gateway] scheme_routes); a
    route that is not listed is refused, and a model that lists none is closed to the scheme
    (medium, until it runs priority scheduling). The lists follow the measured engine contract:
    only routes where the scheme's lower priority actually reaches the engine.
  * /v1/messages/count_tokens generates nothing: allowed where /v1/messages is open.
  * fan-out under one slot is refused on every route: n > 1, best_of > 1, beam search.
"""
from __future__ import annotations

import json

COUNT_TOKENS = "v1/messages/count_tokens"


def refusal(spec, path: str, body: bytes | None) -> str | None:
    """None if a scheme account may send this; otherwise the reason (a stable code first)."""
    open_routes = tuple(getattr(spec, "scheme_routes", ()) or ())
    model = getattr(spec, "served_name", "?")
    if path == COUNT_TOKENS:
        if "v1/messages" in open_routes:
            return None
        return f"scheme_route_closed: /v1/messages is not open to free-scheme accounts on {model}"
    if path not in open_routes:
        if not open_routes:
            return f"scheme_model_closed: {model} is not open to free-scheme accounts"
        return (f"scheme_route_closed: /{path} is not open to free-scheme accounts on {model}; "
                f"open: {', '.join('/' + r for r in open_routes)}")
    try:
        d = json.loads(body) if body else {}
    except (ValueError, TypeError):
        return None                      # the engine answers malformed JSON itself
    if not isinstance(d, dict):
        return None
    for key in ("n", "best_of"):
        v = d.get(key)
        if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and v <= 1):
            return f"scheme_fan_out: {key} must be 1 for free-scheme accounts"
    if d.get("use_beam_search") not in (None, False):
        return "scheme_fan_out: beam search is not available to free-scheme accounts"
    return None
