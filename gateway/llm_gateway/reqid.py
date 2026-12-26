"""Per-request id (v0.4.2 portal foundation, the internal user-platform plan).

A pure-ASGI middleware gives every HTTP request an id the gateway MADE (never one the
client sent: a client-chosen id could collide with or impersonate another user's row
in support lookups), puts it in `scope["state"]["request_id"]` for the handlers
(`request.state.request_id`) and returns it as `x-request-id` on the response. The
inference path stores it on the usage row; a user can quote it to support and the row
is found without any content.
"""
from __future__ import annotations

import secrets

HEADER = b"x-request-id"


def new_request_id() -> str:
    return "req_" + secrets.token_hex(8)


class RequestIdMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = new_request_id()
        state = scope.setdefault("state", {})
        state["request_id"] = rid

        async def send_wrapped(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != HEADER]
                headers.append((HEADER, rid.encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapped)
