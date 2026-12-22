"""v0.5.10/0.5.12: /v1/messages content-block sanitizer (main._sanitize_anthropic_blocks).

vLLM 0.31's Anthropic-compat layer maps only text/image/tool_use/tool_result
for DeepSeek-class models; everything else 400s with
"DeepSeek V4.1 supports text and image content only". The gateway rewrites
unmappable blocks before forwarding. Repro: worker 89366 log 15:00:07
(tool_reference inside tool_result content, Claude-style client).

v0.5.12 (external review): tool_reference is CONVERTED to text (it is the
ToolSearch signal naming discovered tools — dropping it made tool results read
empty), count_tokens is sanitized too, and a message stripped of all blocks
falls back to content "".
"""

import copy

from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_v0362_priority import worker  # noqa: F401 (fixture)
from llm_gateway.main import _sanitize_anthropic_blocks


def _msg(content):
    return {"role": "user", "content": content}


# ====================================================== route-level wiring
# The helper is only half the fix: the hook in _handle must fire on the real
# route path ("v1/messages" — no leading slash; the first deploy shipped
# endswith("/v1/messages") which never matched and the 400 persisted).

def test_route_sanitizes_tool_reference(client, test_env, worker):  # noqa: F811
    body = {
        "model": "glm-5.2",
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "tool_reference", "tool_name": "get_weather"},
                    {"type": "text", "text": "31C"},
                ]},
            ]},
        ],
    }
    r = client.post("/v1/messages", headers=hdr(test_env["tokens"]["member_other"]), json=body)
    assert r.status_code == 200
    fwd = worker.requests[-1]["body"]
    inner = fwd["messages"][0]["content"][0]["content"]
    assert inner == [{"type": "text", "text": "[tool_reference: get_weather]"},
                     {"type": "text", "text": "31C"}]


def test_route_sanitizes_count_tokens(client, test_env, worker):  # noqa: F811
    body = {
        "model": "glm-5.2",
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "tool_reference", "tool_name": "web_search"},
                ]},
            ]},
        ],
    }
    r = client.post("/v1/messages/count_tokens",
                    headers=hdr(test_env["tokens"]["member_other"]), json=body)
    assert r.status_code == 200
    fwd = worker.requests[-1]["body"]
    inner = fwd["messages"][0]["content"][0]["content"]
    assert inner == [{"type": "text", "text": "[tool_reference: web_search]"}]


def test_route_leaves_chat_completions_bodies_untouched(client, test_env, worker):  # noqa: F811
    body = {
        "model": "glm-5.2",
        "messages": [
            {"role": "user", "content": [{"type": "tool_reference", "tool_name": "x"}]},
        ],
    }
    r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member_other"]), json=body)
    assert r.status_code == 200
    fwd = worker.requests[-1]["body"]
    # sanitizer is /v1/messages-only: chat/completions passes through verbatim
    assert fwd["messages"][0]["content"] == [{"type": "tool_reference", "tool_name": "x"}]


# ====================================================== helper semantics

def test_tool_reference_converted_not_dropped():
    """ToolSearch signal must survive: the model needs the tool name."""
    msgs = [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "tool_reference", "tool_name": "get_weather"},
            {"type": "text", "text": "31C"},
        ]},
    ]}]
    dropped, converted = _sanitize_anthropic_blocks(msgs)
    assert dropped == 0 and converted == 1
    inner = msgs[0]["content"][0]["content"]
    assert inner == [{"type": "text", "text": "[tool_reference: get_weather]"},
                     {"type": "text", "text": "31C"}]
    assert msgs[0]["content"][0]["tool_use_id"] == "t1"


def test_tool_reference_only_result_becomes_text_not_empty():
    """The ToolSearch corner: a result of only tool_reference blocks must not
    read as an empty tool result."""
    msgs = [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t2", "content": [
            {"type": "tool_reference", "tool_name": "mcp__fs__read"},
            {"type": "tool_reference", "tool_name": "mcp__fs__write"},
        ]},
    ]}]
    dropped, converted = _sanitize_anthropic_blocks(msgs)
    assert dropped == 0 and converted == 2
    inner = msgs[0]["content"][0]["content"]
    assert inner == [
        {"type": "text", "text": "[tool_reference: mcp__fs__read]"},
        {"type": "text", "text": "[tool_reference: mcp__fs__write]"},
    ]


def test_thinking_block_at_message_level_dropped():
    msgs = [
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "answer"},
        ]},
    ]
    dropped, converted = _sanitize_anthropic_blocks(msgs)
    assert dropped == 1 and converted == 0
    assert msgs[0]["content"] == [{"type": "text", "text": "answer"}]


def test_message_with_only_unmappable_blocks_falls_back_to_empty_string():
    msgs = [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]}]
    dropped, converted = _sanitize_anthropic_blocks(msgs)
    assert dropped == 1 and converted == 0
    assert msgs[0]["content"] == ""  # never []


def test_supported_blocks_untouched():
    original = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t3", "name": "f", "input": {"a": 1}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t3", "content": [{"type": "text", "text": "ok"}]},
            {"type": "text", "text": "next"},
            {"type": "image", "source": {"kind": "base64", "data": "x"}},
        ]},
        {"role": "user", "content": "plain string content"},
    ]
    msgs = copy.deepcopy(original)
    assert _sanitize_anthropic_blocks(msgs) == (0, 0)
    assert msgs == original


def test_malformed_entries_ignored():
    msgs = ["not-a-dict", {"role": "user", "content": None},
            {"role": "user", "content": ["not-a-block", {"type": "text", "text": "hi"}]}]
    dropped, converted = _sanitize_anthropic_blocks(msgs)
    assert dropped == 1 and converted == 0  # only the non-dict block inside the last message
    assert msgs[2]["content"] == [{"type": "text", "text": "hi"}]
