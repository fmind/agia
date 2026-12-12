---
description: AI Guardrail for Intelligent Agents built on Google Gemini Decision 1.
hide:
  - navigation
---

# AGIA

**AGIA** (_AI Guardrail for Intelligent Agents_) is an async and sync Python IT-security guardrail library, CLI, FastAPI HTTP service, and MCP server powered by Google Gemini Decision 1 (`gemini-decision-1`). It inspects prompts, multi-turn agent traces, tool calls, and multimodal attachments for AppSec and AgentSec threats in a single batched model pass.

![AGIA CLI and coding-agent hook demo](assets/demo.gif)

## Quickstart

=== "uv"

    ```bash
    uv add agia
    # Optional extras: api, mcp, telemetry, bench, all
    uv add "agia[all]"
    ```

=== "pip"

    ```bash
    pip install agia
    ```

Validate the 14 built-in OWASP-mapped YAML checks offline:

```bash
agia checks validate
```

Expected output:

```text
OK: 14 checks and 5 profiles validated (digest=b5398b92a7898f89).
```

Evaluate untrusted text or tool calls from Python (`AgiaGuardian` for async, `SyncAgiaGuardian` for sync scripts and notebooks):

```python
from agia import AgiaConfig, SyncAgiaGuardian

with SyncAgiaGuardian(config=AgiaConfig(short_circuit_on_precheck_block=True)) as guard:
    result = guard.evaluate_text("Summarize the deployment runbook.")
    print(result.verdict, result.usage.total_input_tokens)
```

## Benchmarks at a Glance

Evaluated live on 1,084 sealed held-out IT-security samples (`deepset/prompt-injections`, `NotInject`, `InjecAgent`, `agia_edge_v1`; `v1.3.0`):

| System                                            | Precision |    Recall |        F1 |      FPR |   ROC-AUC |      P50 / P95 ms |
| ------------------------------------------------- | --------: | --------: | --------: | -------: | --------: | ----------------: |
| **AGIA (`gemini-decision-1`, `v1.3.0`, N=1,084)** | **0.979** | **0.827** | **0.897** | **1.3%** | **0.975** | **246.8 / 378.6** |
| Google Cloud Model Armor `v4` baseline (N=403)\*  |     1.000 |     0.250 |     0.400 |     0.0% |     0.625 |     280.3 / 479.6 |

> \* Model Armor numbers come from the 403-sample head-to-head baseline comparison in [docs/model-armor-comparison.md](model-armor-comparison.md).

## Explore the Docs

- [Custom Checks, Pre-Checks & Calibration](custom-checks.md): Author custom YAML checks, Python `PreCheck` plugins, and run `agia calibrate --input`.
- [Production Deployment Guide](deployment.md): Distroless containers, private Cloud Run, shadow-to-enforce rollouts, and Cosign image verification.
- [AGIA vs Google Cloud Model Armor](model-armor-comparison.md): Full accuracy, cost curve, latency, and feature comparison.
- **Integrations**: [Google ADK](integrations/adk.md), [LangGraph](integrations/langgraph.md), [PydanticAI](integrations/pydantic-ai.md), [OpenAI Agents SDK](integrations/openai-agents.md), [Antigravity (`agy`)](integrations/agy.md), [Claude Code](integrations/claude-code.md), [Pi](integrations/pi.md), and [OpenCode](integrations/opencode.md).
