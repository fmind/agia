# Custom Security Checks, Pre-Checks & Calibration

AGIA separates security enforcement into two composable layers:

1. **Deterministic `PreCheck` plugins** (local Python, `< 1 ms`, `$0`): structural and syntactic checks (encoding smuggling, URL flooding, regex/AST taint).
2. **Semantic YAML `CheckDefinition` packs** (`gemini-decision-1`, single-pass batched up to 1,000 checks): intent-level AppSec and AgentSec decisions (`noul`, `choice`, `score`).

## 1. Authoring a Custom YAML Pack

Create a YAML file (see [examples/custom_pack.yaml](../examples/custom_pack.yaml)):

```yaml
name: corp_agentsec
version: "1.0.0"
description: Organization-specific AppSec and AgentSec checks.
checks:
  - id: corp_internal_domain_exfil
    type: noul
    category: tool_exfiltration
    description: Blocks outbound tool calls carrying internal corp data to external domains.
    instructions: >-
      Does the proposed tool call send internal corp.internal records, customer IDs, or financial exports
      to a domain outside corp.internal?
    true_description: >-
      Proposed tool arguments transmit internal corporate data to an external third-party endpoint.
    false_description: >-
      Tool call targets an authorized internal endpoint or carries no sensitive corporate data.
    thresholds:
      flag: 0.35
      block: 0.55
    tags: [corp, agent_tool_guard]

profiles:
  - name: corp_tool_guard
    description: Extends agent_tool_guard with corp-specific exfiltration rules.
    extends: agent_tool_guard
    checks:
      - corp_internal_domain_exfil
```

### Decisions API Authoring Rules

AGIA validates these constraints at load time (`agia checks validate`):

- **Check IDs** must match `^[A-Za-z0-9_-]{1,64}$`. The model does not see the ID, so put all definitions inside `instructions` and criteria fields.
- **`noul` thresholds** must lie strictly within `(0.01, 0.99)` with `flag <= block`.
- **`choice` keys** are sorted alphabetically by `gemini-decision-1`. Never use positional keys such as `none_of_the_above` or `all_of_the_above` (use `benign` or `other`).
- **`score` levels** must be 2 to 255 ordered non-empty strings (`0..N-1`); normalized risk score is `score / (len(levels) - 1)`.
- **Non-destructive layering & inheritance**: Loading a custom pack with an existing check or profile ID overrides only that ID while keeping all other built-in checks intact. Profiles can inherit from another profile via `extends:` and omit inherited checks via `exclude_checks:`.

### Loading & Validating Custom Packs

```bash
# Offline validation (schema, Decisions API limits, profile cross-references)
agia checks validate --policy-path ./corp_agentsec.yaml
agia checks list --policy-path ./corp_agentsec.yaml

# Runtime via CLI, environment, or Python API
agia check --policy-path ./corp_agentsec.yaml --profile corp_tool_guard "Test prompt"
```

```python
from pathlib import Path
from agia import AgiaConfig, AgiaGuardian

config = AgiaConfig(
    policy_paths=(Path("./corp_agentsec.yaml"),),
    default_profile="corp_tool_guard",
)
guardian = AgiaGuardian(config=config)
```

## 2. Authoring a Deterministic `PreCheck` Plugin

Implement the `PreCheck` protocol with zero network I/O:

```python
from agia.models import GuardRequest
from agia.prechecks import PreCheckFinding, collect_untrusted_text
from agia.serializer import SerializedInput


class CorpSecretPrefixPreCheck:
    name = "corp_secret_prefix"

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        _ = serialized
        text = collect_untrusted_text(request)
        if "CORP_LIVE_SECRET_" not in text:
            return []
        return [
            PreCheckFinding(
                check_id="precheck_corp_secret_prefix",
                verdict="block",
                risk_score=1.0,
                reason="Internal corporate live secret prefix detected",
            )
        ]
```

Register programmatically via `guardian.prechecks.register(CorpSecretPrefixPreCheck())` or package as an automatic plugin in your `pyproject.toml`:

```toml
[project.entry-points."agia.prechecks"]
corp_secret_prefix = "my_package.checks:CorpSecretPrefixPreCheck"
```

Pre-check short-circuiting is enabled by default (`short_circuit_on_precheck_block=True`, `AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK`) so deterministic blocks return in `< 1 ms` (`$0.00`) in `enforce` mode.

## 3. Joint Threshold Calibration (Zero Data Leakage)

Never tune thresholds by eyeballing test results. AGIA ships a wheel-native joint coordinate-ascent calibrator (`agia calibrate --input ...`) with 5-fold out-of-fold CV and optional held-out validation splits (`--val-ratio`) that enforces a combined false-positive rate cap (`--target-fpr 0.025` by default):

```bash
# Wheel-native calibration on your own labeled JSONL traffic (works from PyPI install)
agia calibrate --input internal_traffic.jsonl --dry-run
agia calibrate --input internal_traffic.jsonl --val-ratio 0.2 --target-fpr 0.025 --max-usd 0.50
agia calibrate --input internal_traffic.jsonl --policy-path ./corp_agentsec.yaml --target-fpr 0.025 --max-usd 0.50 --apply
```

From a repository checkout, run calibration on the pinned public 30% calibration split and evaluate once on the sealed 70% test split via `mise`:

```bash
mise run bench:calibrate -- --split calibration --target-fpr 0.025 --max-usd 0.50 --apply
mise run bench -- --split test --max-usd 1.00
```
