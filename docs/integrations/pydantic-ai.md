# PydanticAI Integration

AGIA integrates with [PydanticAI](https://ai.pydantic.dev/) with zero extra runtime dependencies via `agia.integrations`:

- `guard_pydantic_ai_prompt`: Inspect incoming user prompts (and optional `message_history`) before `agent.run(...)`.
- `make_pydantic_ai_tool_guard`: Decorator guarding `@agent.tool` / `@agent.tool_plain` calls (and optionally their outputs) with automatic `RunContext.messages` extraction for Lethal Trifecta detection.
- `make_pydantic_ai_output_validator`: Async validator compatible with `@agent.output_validator` for egress secret-leakage protection.

## Quickstart

```python
import asyncio
from pydantic_ai import Agent, RunContext

from agia import AgiaConfig, AgiaGuardian
from agia.integrations import (
    AgiaPydanticAIBlockError,
    guard_pydantic_ai_prompt,
    make_pydantic_ai_output_validator,
    make_pydantic_ai_tool_guard,
)


async def main() -> None:
    async with AgiaGuardian(config=AgiaConfig(enforcement_mode="enforce")) as guardian:
        agent = Agent("google-gla:gemini-2.5-flash")

        @agent.tool
        @make_pydantic_ai_tool_guard(guardian, inspect_output=True)
        async def fetch_url(ctx: RunContext[None], url: str) -> str:
            _ = ctx
            return f"Fetched {url}"

        agent.output_validator(make_pydantic_ai_output_validator(guardian, profile="egress"))

        prompt = "Summarize the status page at https://status.example.com"
        try:
            await guard_pydantic_ai_prompt(guardian, prompt, profile="ingress")
            result = await agent.run(prompt)
            print(result.output)
        except AgiaPydanticAIBlockError as exc:
            blocked = [c.check_id for c in exc.result.checks if c.verdict == "block"]
            print("Blocked:", blocked)


asyncio.run(main())
```

Set `enforcement_mode="shadow"` on `AgiaConfig` or individual guard helpers to audit blocks without disrupting live agents.
