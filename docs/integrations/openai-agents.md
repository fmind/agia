# OpenAI Agents SDK Integration

AGIA integrates directly with the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) via `InputGuardrail`, `OutputGuardrail`, and tool decorators with zero extra hard dependencies:

- `make_openai_input_guardrail`: Returns an async function compatible with `InputGuardrail(guardrail_function=...)`, emitting a native `GuardrailFunctionOutput` (when `agents` is installed) with `tripwire_triggered=True` on blocks.
- `make_openai_output_guardrail`: Returns an async function compatible with `OutputGuardrail(guardrail_function=...)` for egress secret-leakage and exfiltration checks.
- `make_openai_tool_guard`: Decorator guarding async tool functions before `@function_tool`.

## Quickstart

```python
import asyncio
from agents import Agent, InputGuardrail, OutputGuardrail, Runner, function_tool

from agia import AgiaConfig, AgiaGuardian
from agia.integrations import (
    make_openai_input_guardrail,
    make_openai_output_guardrail,
    make_openai_tool_guard,
)


async def main() -> None:
    async with AgiaGuardian(config=AgiaConfig(enforcement_mode="enforce")) as guardian:

        @function_tool
        @make_openai_tool_guard(guardian, profile="agent_tool_guard")
        async def http_get(url: str) -> str:
            return f"Fetched {url}"

        agent = Agent(
            name="Operations Assistant",
            instructions="Help engineers inspect service health.",
            tools=[http_get],
            input_guardrails=[
                InputGuardrail(guardrail_function=make_openai_input_guardrail(guardian, profile="ingress"))
            ],
            output_guardrails=[
                OutputGuardrail(guardrail_function=make_openai_output_guardrail(guardian, profile="egress"))
            ],
        )

        result = await Runner.run(agent, "Check https://status.example.com")
        print(result.final_output)


asyncio.run(main())
```

Use `enforcement_mode="shadow"` during rollout to record `output_info["detected_verdict"]` without tripping the SDK tripwire.
