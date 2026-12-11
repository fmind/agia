# Google ADK Integration

Attach AGIA directly to a Google Agent Development Kit (ADK) agent using the zero-dependency callback factories in `agia.integrations.adk`. Each callback evaluates prompts, proposed tool calls, or tool outputs in a single batched `gemini-decision-1` pass.

## Callbacks

- `make_before_model_callback`: Screens conversation history and system context before the LLM call.
- `make_before_tool_callback`: Screens proposed tool calls using the `agent_tool_guard` profile before execution.
- `make_after_tool_callback`: Screens untrusted tool outputs for indirect prompt injection and secret leakage.

## Copy-Pasteable Example

```python
from google.adk.agents import Agent

from agia import AgiaConfig, AgiaGuardian, ProviderConfig
from agia.integrations.adk import (
    make_after_tool_callback,
    make_before_model_callback,
    make_before_tool_callback,
)

guardian = AgiaGuardian(
    AgiaConfig(
        provider=ProviderConfig(provider="aistudio"),
        enforcement_mode="enforce",
        on_backend_error="fail_closed",
    )
)

agent = Agent(
    name="security_guarded_assistant",
    model="gemini-2.5-flash",
    instruction="You are a helpful engineering assistant.",
    before_model_callback=make_before_model_callback(guardian, profile="ingress"),
    before_tool_callback=make_before_tool_callback(guardian, profile="agent_tool_guard"),
    after_tool_callback=make_after_tool_callback(guardian, profile="egress"),
)
```

## Shadow Rollout

Pass `enforcement_mode="shadow"` to any callback factory to log full detection verdicts while returning `None` (non-blocking) during rollout.

```python
before_tool = make_before_tool_callback(
    guardian,
    profile="agent_tool_guard",
    enforcement_mode="shadow",
)
```

## Vertex AI / ADC

To run on Google Cloud Vertex AI with Application Default Credentials (ADC), set `provider="vertex"` and your `project` and `location` in `ProviderConfig`:

```python
guardian = AgiaGuardian(
    AgiaConfig(
        provider=ProviderConfig(
            provider="vertex",
            project="your-gcp-project",
            location="us-central1",
        )
    )
)
```
