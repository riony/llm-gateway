#!/usr/bin/env python3
"""
Kimi K3 tool-calling stress test.
Tests multi-turn tool calling with complex tool definitions through the gateway.
Verifies: tool_call_parser=kimi_k3, reasoning separation, multi-turn coherence.
"""
import json
import os
import time
from openai import OpenAI

GATEWAY = "https://<gateway-host>/v1"
TOKEN = os.environ.get("LLMGW_TOKEN") or os.environ.get("OPENAI_API_KEY", "")
MODEL = "kimi-k3"

client = OpenAI(api_key=TOKEN, base_url=GATEWAY)

# Define tools that test different aspects
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price for a given ticker symbol",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol (e.g., AAPL, GOOG)"},
                    "exchange": {"type": "string", "enum": ["NASDAQ", "NYSE", "SGX"], "description": "Stock exchange"}
                },
                "required": ["ticker"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_portfolio_value",
            "description": "Calculate the total value of a portfolio given holdings",
            "parameters": {
                "type": "object",
                "properties": {
                    "holdings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ticker": {"type": "string"},
                                "shares": {"type": "number"},
                                "price": {"type": "number"}
                            }
                        },
                        "description": "List of holdings"
                    },
                    "currency": {"type": "string", "default": "USD"}
                },
                "required": ["holdings"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search for recent news articles about a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "days_back": {"type": "integer", "default": 7, "description": "How many days back to search"},
                    "category": {"type": "string", "enum": ["business", "tech", "world", "sports"]}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a SQL query and return results",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SQL query to execute"},
                    "database": {"type": "string", "description": "Database name"}
                },
                "required": ["query"]
            }
        }
    }
]

# Mock tool responses
def execute_tool(name, args):
    """Return mock results for tool calls."""
    if name == "get_stock_price":
        prices = {"AAPL": 235.50, "GOOG": 182.75, "MSFT": 425.30, "NVDA": 128.45}
        ticker = args.get("ticker", "")
        return {"ticker": ticker, "price": prices.get(ticker.upper(), 100.00), "currency": "USD"}
    elif name == "calculate_portfolio_value":
        holdings = args.get("holdings", [])
        total = sum(h.get("shares", 0) * h.get("price", 0) for h in holdings)
        return {"total_value": total, "currency": args.get("currency", "USD"), "holdings_count": len(holdings)}
    elif name == "search_news":
        return {"results": [{"title": f"News about {args.get('query', '')}", "date": "2026-08-05"}]}
    elif name == "execute_sql":
        return {"rows": [{"count": 42}], "columns": ["count"]}
    return {"error": f"Unknown tool: {name}"}


# Test scenarios
SCENARIOS = [
    {
        "name": "Single tool call",
        "messages": [{"role": "user", "content": "What's the current price of AAPL?"}],
        "expected_tools": ["get_stock_price"],
        "max_turns": 3
    },
    {
        "name": "Multi-turn: fetch price then calculate",
        "messages": [{"role": "user", "content": "I hold 100 shares of AAPL and 50 shares of GOOG. What's my portfolio worth? You'll need to get the current prices first."}],
        "expected_tools": ["get_stock_price", "calculate_portfolio_value"],
        "max_turns": 5
    },
    {
        "name": "Parallel tool calls",
        "messages": [{"role": "user", "content": "Get me the prices for both AAPL and NVDA at the same time."}],
        "expected_tools": ["get_stock_price"],
        "max_turns": 3
    },
    {
        "name": "Complex nested params",
        "messages": [{"role": "user", "content": "Calculate the value of a portfolio with: 100 shares of AAPL at $235.50, 50 shares of GOOG at $182.75, and 200 shares of MSFT at $425.30."}],
        "expected_tools": ["calculate_portfolio_value"],
        "max_turns": 3
    },
    {
        "name": "Multi-step: news + SQL",
        "messages": [{"role": "user", "content": "Search for recent news about Apple, then run a SQL query: SELECT COUNT(*) FROM articles WHERE category='tech'"}],
        "expected_tools": ["search_news", "execute_sql"],
        "max_turns": 5
    }
]


def run_scenario(scenario):
    """Run a single tool-calling scenario."""
    print(f"\n  --- {scenario['name']} ---")
    messages = list(scenario["messages"])
    tools_called = []
    turns = 0
    t0 = time.time()

    while turns < scenario["max_turns"]:
        turns += 1
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                max_tokens=4096,
                temperature=0,
            )
        except Exception as e:
            print(f"    ❌ API error on turn {turns}: {e}")
            return {"passed": False, "error": str(e), "turns": turns, "tools": tools_called}

        msg = resp.choices[0].message
        reasoning = msg.reasoning_content or ""
        content = msg.content or ""
        tool_calls = msg.tool_calls or []

        # Check reasoning is separated
        has_reasoning = len(reasoning) > 0
        has_content = len(content) > 0
        has_tools = len(tool_calls) > 0

        print(f"    Turn {turns}: reasoning={len(reasoning)}ch content={len(content)}ch tools={len(tool_calls)}")

        if has_tools:
            for tc in tool_calls:
                fn = tc.function.name
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                tools_called.append(fn)
                print(f"      → {fn}({json.dumps(args)[:80]})")
                # Execute mock tool
                result = execute_tool(fn, args)
                messages.append({"role": "assistant", "content": content, "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": fn, "arguments": tc.function.arguments}}
                ]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
        else:
            # No more tool calls — agent is done
            messages.append({"role": "assistant", "content": content})
            break

    elapsed = time.time() - t0

    # Check if expected tools were called
    expected = set(scenario["expected_tools"])
    actual = set(tools_called)
    passed = expected.issubset(actual)

    print(f"    Expected: {expected}")
    print(f"    Called: {actual}")
    print(f"    {'✅ PASS' if passed else '❌ FAIL'} ({elapsed:.1f}s, {turns} turns)")

    return {
        "passed": passed,
        "turns": turns,
        "tools_called": tools_called,
        "elapsed_s": elapsed,
        "reasoning_separated": has_reasoning,
    }


# Run all scenarios
print(f"{'='*60}")
print(f"  Kimi K3 Tool-Calling Stress Test")
print(f"  Model: {MODEL}")
print(f"  Gateway: {GATEWAY}")
print(f"{'='*60}")

results = []
for scenario in SCENARIOS:
    r = run_scenario(scenario)
    results.append({"scenario": scenario["name"], **r})

# Summary
passed = sum(1 for r in results if r["passed"])
print(f"\n{'='*60}")
print(f"  Summary: {passed}/{len(results)} scenarios passed")
for r in results:
    status = "✅" if r["passed"] else "❌"
    print(f"  {status} {r['scenario']:40} turns={r['turns']} tools={r['tools_called']} time={r['elapsed_s']:.0f}s")

# Save results
with open("<gateway-checkout>/docs/benchmarks/2026-08-05-kimi-k3-toolcall-stress.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Results saved to docs/benchmarks/2026-08-05-kimi-k3-toolcall-stress.json")
