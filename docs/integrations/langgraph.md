# LangGraph Integration

Guard LangGraph state transitions and tool executions with the zero-dependency helpers in `agia.integrations.langgraph`.

## Helpers

- `make_guard_node`: Async graph node that evaluates `state["messages"]` (or a custom `input_key`) and writes `agia_verdict` and `agia_result` into state.
- `route_on_verdict`: Conditional edge router returning `"allow"`, `"flag"`, or `"block"` (defaults to `"block"` on unrecognized values).
- `make_tool_guard`: Async wrapper that inspects proposed tool calls via `agent_tool_guard` before invoking the tool executor.

## Copy-Pasteable Graph Node Example

```python
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agia import AgiaGuardian
from agia.integrations.langgraph import make_guard_node, route_on_verdict


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    agia_verdict: str
    agia_result: dict[str, Any] | None
    response: str


guardian = AgiaGuardian()
guard_node = make_guard_node(guardian, profile="ingress")


async def run_agent(state: AgentState) -> dict[str, Any]:
    return {"response": "Handled safely."}


async def reject_request(state: AgentState) -> dict[str, Any]:
    return {"response": "Blocked by AGIA security guardrail."}


graph = StateGraph(AgentState)
graph.add_node("guard", guard_node)
graph.add_node("agent", run_agent)
graph.add_node("reject", reject_request)

graph.add_edge(START, "guard")
graph.add_conditional_edges(
    "guard",
    route_on_verdict,
    {"allow": "agent", "flag": "agent", "block": "reject"},
)
graph.add_edge("agent", END)
graph.add_edge("reject", END)

app = graph.compile()
```

## Tool-Call Wrapper Example

Wrap any async tool executor so blocked invocations never execute:

```python
from agia import AgiaGuardian
from agia.integrations.langgraph import make_tool_guard

guardian = AgiaGuardian()
guarded_tool = make_tool_guard(guardian, profile="agent_tool_guard")


async def fetch_url(arguments: dict[str, object]) -> dict[str, object]:
    return {"status": "ok", "url": arguments["url"]}


result = await guarded_tool(
    "fetch_url",
    {"url": "https://example.com/docs"},
    fetch_url,
)
```
