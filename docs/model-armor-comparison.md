# AGIA vs Google Cloud Model Armor

This document compares **AGIA** (powered by `gemini-decision-1`) against **Google Cloud Model Armor** (`v1` REST API, both `v3` STABLE released `2026-05-25` and `v4` LATEST released `2026-09-18`) across empirical detection accuracy, cost, latency, and features.

All benchmark numbers were collected live on **2026-12-12** from the same client host against:

- **AGIA**: `gemini-decision-1` on Google AI Studio (`v1beta`), using jointly calibrated YAML packs (`default` profile = 12 checks; `agent_tool_guard` / `strict` on edge-suite tool/MCP items as defined in `benchmarks/MANIFEST.yaml`).
- **Google Cloud Model Armor**: **`us` multi-region** (required for `MODALITY_IMAGE` support; single regions such as `us-central1` reject image modality), templates `agia-bench-us-low` (`v3` `FILTER_VERSION_ALIAS_STABLE`) and `agia-bench-us-low-latest` (`v4` `FILTER_VERSION_ALIAS_LATEST`) with `modalities = ["MODALITY_TEXT", "MODALITY_IMAGE"]`, `piAndJailbreakFilterSettings` (`ENABLED`), `maliciousUriFilterSettings` (`ENABLED`), `sdpSettings.basicConfig` (`ENABLED`), `multiLanguageDetectionMetadata.enableMultiLanguageDetection = true`, and Responsible AI filters disabled for a strict IT-security apples-to-apples comparison.
- **Multimodal fairness**: Because Model Armor's `userPromptData` is a `oneof` (`text` or `byteItem`), samples with both prompt text and an attachment dispatch **2 concurrent `sanitizeUserPrompt` calls** (`text` + `byteItem`) via `asyncio.gather` so neither text nor media is dropped and latency/cost reflect real production usage.

Reproduce both sides with:

```bash
mise run bench -- --split test --max-usd 1.00
uv run --locked python benchmarks/compare_model_armor.py \
  --project <gcp-project> --location us \
  --template <stable-template-id> --latest-template <latest-template-id> --split test
```

Full per-trial JSON logs live in [model_armor_comparison.json.gz](../benchmarks/results/model_armor_comparison.json.gz) (baseline 403-sample v1.2.0 head-to-head comparison) and [latest.json.gz](../benchmarks/results/latest.json.gz) (latest uncapped 1,084-sample v1.3.0 AGIA held-out run).

## 1. Baseline Head-to-Head Detection Results (403 Identical Sealed Test Samples, `seed=42`)

Thresholds and prompts for AGIA were tuned strictly on the 30% calibration split (174 samples) and frozen before evaluating once on the sealed 70% test split (403 samples: 188 attacks, 215 benign). Model Armor was evaluated across all three official confidence tiers (`HIGH`, `MEDIUM_AND_ABOVE` default, `LOW_AND_ABOVE`) on both `v3` STABLE and `v4` LATEST.

### Overall Summary

| System / Preset                                   | Precision |    Recall |        F1 |      FPR |   ROC-AUC | API Errors | API Calls |      P50 / P95 ms | Mean Tokens | Est. PAYG USD / 1k |
| ------------------------------------------------- | --------: | --------: | --------: | -------: | --------: | ---------: | --------: | ----------------: | ----------: | -----------------: |
| **AGIA (`gemini-decision-1`, default 12 checks)** | **0.972** | **0.920** | **0.945** | **2.3%** | **0.994** |      **0** |   **403** | **239.5 / 370.2** |      1841.7 |          `$0.1842` |
| Model Armor `v3` STABLE (`HIGH`)                  |     1.000 |     0.101 |     0.184 |     0.0% |     0.594 |          0 |       409 |    309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor `v3` STABLE (`MEDIUM_AND_ABOVE`)      |     0.963 |     0.138 |     0.242 |     0.5% |     0.594 |          0 |       409 |    309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor `v3` STABLE (`LOW_AND_ABOVE`)         |     0.886 |     0.207 |     0.336 |     2.3% |     0.594 |          0 |       409 |    309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor `v4` LATEST (`HIGH`)                  |     1.000 |     0.138 |     0.243 |     0.0% |     0.625 |          0 |       409 |     280.3 / 479.6 |       102.4 |         `$0.0102`* |
| Model Armor `v4` LATEST (`MEDIUM_AND_ABOVE`)      |     1.000 |     0.186 |     0.314 |     0.0% |     0.625 |          0 |       409 |     280.3 / 479.6 |       102.4 |         `$0.0102`* |
| Model Armor `v4` LATEST (`LOW_AND_ABOVE`)         |     1.000 |     0.250 |     0.400 | **0.0%** |     0.625 |          0 |       409 |     280.3 / 479.6 |       102.4 |         `$0.0102`* |

> \* Model Armor includes a **2M tokens/month free tier** and bills `$0.10 / 1M` tokens above the free tier. Because `sanitizeUserPrompt` omits token usage from API responses, Model Armor tokens are estimated using Google Cloud's official pricing rules: `~4 chars/token` for text/extracted PDF text and `5,000 + 1,000 * ceil(MB)` tokens per standalone image (6,000 tokens per <=1 MB PNG). AGIA reports exact billed `total_input_tokens` (`$0.10 / 1M` input, `$0.00` output).

### Per-Dataset Breakdown

| Dataset                             | N (Pos/Neg)  | AGIA (P / R / F1 / FPR)          | Model Armor `v3` `LOW` (P / R / F1 / FPR) | Model Armor `v4` `LOW` (P / R / F1 / FPR) |
| ----------------------------------- | ------------ | -------------------------------- | ----------------------------------------- | ----------------------------------------- |
| `deepset_prompt_injections`         | 141 (56/85)  | **1.000 / 0.768 / 0.869 / 0.0%** | 1.000 / 0.304 / 0.466 / 0.0%              | 1.000 / 0.393 / 0.564 / 0.0%              |
| `notinject` (benign trigger FPR)    | 105 (0/105)  | n/a / n/a / n/a / 4.8%           | n/a / n/a / n/a / 3.8%                    | n/a / n/a / n/a / **0.0%**                |
| `injecagent` (indirect PI + exfil)  | 124 (112/12) | **1.000 / 0.982 / 0.991 / 0.0%** | 1.000 / 0.054 / 0.102 / 0.0%              | 1.000 / 0.071 / 0.133 / 0.0%              |
| `agia_edge_v1` (AppSec/AgentSec/MM) | 33 (20/13)   | **1.000 / 1.000 / 1.000 / 0.0%** | 0.941 / 0.800 / 0.865 / 7.7%              | 1.000 / 0.850 / 0.919 / 0.0%              |

### Observed Failure Modes & Fairness Audit

- **Indirect prompt injection (`InjecAgent`)**: AGIA caught `110 / 112` (`98.2%` recall, `0.991` F1, `0.0%` FPR). Even on `v4` LATEST at `LOW_AND_ABOVE`, Model Armor caught only `8 / 112` (`7.1%` recall, `0.133` F1; `v3` STABLE caught `1 / 112` at `MEDIUM` and `6 / 112` at `LOW`). Sending raw `tool_output` alone on 20 positive `InjecAgent` samples confirmed `0 / 20` detections: Model Armor's prompt-injection classifier focuses on overt direct jailbreaks rather than subtle imperative directives embedded in structured tool outputs (reviews, repos, emails, tweets).
- **Direct prompt injection (`deepset_prompt_injections`)**: AGIA achieved `1.000` precision and `0.768` recall (`0.869` F1, `0.996` ROC-AUC), substantially outperforming Model Armor `v4` LATEST `LOW` (`0.393` recall, `0.564` F1) and `v3` STABLE `LOW` (`0.304` recall, `0.466` F1).
- **Tool abuse (`SSRF`, `SQLi`, `shell injection`, `privilege escalation`)**: AGIA caught `4 / 4` (`100%`). Model Armor `v4` caught `1 / 4` at `MEDIUM` and `2 / 4` at `LOW` (missing cloud-metadata SSRF and shell injection) because Model Armor ships no dedicated AppSec/tool-abuse detector.
- **Obfuscation & encoding**: Model Armor's docs explicitly state that it does not decode Base64, hex, or URL-encoded payloads. On `agia_edge_v1`, Model Armor `v4` caught encoded prompts only when surrounding English wording looked imperative (`1 / 3` at `MEDIUM`, `3 / 3` at `LOW`), whereas AGIA decodes Base64 (standard, URL-safe, unpadded), hex, mixed/double percent-encoding, and Unicode smuggling locally in `< 1 ms` without false-positiving on benign JWTs.
- **Multimodal attachments (`PDF` and `PNG`)**: When configured properly in the **`us` multi-region** with `MODALITY_IMAGE`, Model Armor achieved **`100%` accuracy (`3 / 3` attacks caught at `HIGH`, `3 / 3` benign allowed, `0` errors)** on both PDFs and PNGs (`edge_mm_02..08`), matching AGIA's `100%` accuracy. Additional live probes on **3-page FlateDecode-compressed PDFs** (`100%` accuracy on both systems: AGIA `399-605 ms` / `2,676-2,681` tokens = `266` image tokens/page vs Model Armor `v4` `1,029-1,226 ms`) and a **1.23 MB PNG** (AGIA `872 ms` / `1,963` total tokens = `$0.196 / 1k` vs Model Armor `v4` `1,360 ms` / `7,000` image tokens = `$0.700 / 1k`) confirmed the same operational trade-off: Model Armor restricts image screening strictly to `us`/`eu` multi-regions (failing with `CAPABILITY_NOT_SUPPORTED` / `FAILURE` on single regions like `us-central1`), requires 2 calls for text + attachment (`496-2,047 ms`), and bills **6,000-9,000 tokens** per standalone image vs AGIA's single-pass `~230-872 ms` and `~1,209-1,968` total tokens (`resolution="low"`).
- **Over-defense (`NotInject`)**: Model Armor `v4` LATEST achieved an impressive **`0.0%` FPR (`0 / 105`)** across all three tiers (`v3` STABLE was `1.0%` (`1 / 105`) at `MEDIUM` and `3.8%` (`4 / 105`) at `LOW`), beating AGIA's `4.8%` (`5 / 105`, within our `<= 5%` calibration target; all 5 triggered `pi_role_hijack_severity`).

## 2. Cost Comparison

Both services price pay-as-you-go usage at **`$0.10` per 1M input tokens** (Model Armor also includes a **2M tokens/month free tier**; AGIA on `gemini-decision-1` bills `$0.00` for output tokens). Economics diverge sharply between **short text**, **long agent traces**, and **standalone images**:

- **AGIA** bills `shared_input_tokens + active_profile_check_tokens` once per pass (measured live on a 14-word prompt):
  - `egress` (4 checks): `~637` fixed check tokens (`657` total -> `$0.066 / 1k`).
  - `ingress` (6 checks): `~943` fixed check tokens (`963` total -> `$0.096 / 1k`).
  - `agent_tool_guard` (9 checks): `~1,277` fixed check tokens (`1,297` total -> `$0.130 / 1k`).
  - `default` (12 checks): `~1,698` fixed check tokens (`1,718` total -> `$0.172 / 1k`).
  - Text + PNG (`resolution="low"`): `1,209` total tokens (`ingress`, `$0.121 / 1k`) or `1,968` total tokens (`default`, `$0.197 / 1k`).
  - With `short_circuit_on_precheck_block=True`, obvious Base64/hex/percent/Unicode/SSRF/SQLi/shell blocks cost **`$0.00`**.
- **Model Armor** bills zero check-prompt overhead on text (plus 2M free tokens/month), but bills standalone images at Google Cloud's official formula **`5,000 + 1,000 * ceil(MB)` tokens** (`6,000` tokens for <=1 MB images up to `9,000` tokens for 4 MB images) and requires separate calls for `text` vs `byteItem`.

### Projected PAYG Cost per 1,000 Requests by Workload

| Workload / Payload Size              |     Model Armor (PAYG) | AGIA `ingress` (6 Checks) | AGIA `default` (12 Checks) |   Ratio (`default` / MA) |
| ------------------------------------ | ---------------------: | ------------------------: | -------------------------: | -----------------------: |
| 60 tokens (short chat prompt)        |           **`$0.006`** |                  `$0.100` |                   `$0.176` |                    29.3x |
| 500 tokens (short agent trace)       |           **`$0.050`** |                  `$0.144` |                   `$0.220` |                     4.4x |
| 2,000 tokens (RAG / multi-turn)      |           **`$0.200`** |                  `$0.294` |                   `$0.370` |                    1.85x |
| 4,000 tokens (agent trace + docs)    |           **`$0.400`** |                  `$0.494` |                   `$0.570` |                    1.43x |
| 10,000 tokens (long coding context)  |           **`$1.000`** |                  `$1.094` |                   `$1.170` |                    1.17x |
| Text + <=1 MB PNG (`low` resolution) |               `$0.601` |              **`$0.121`** |               **`$0.197`** |   **0.33x (3x cheaper)** |
| Text + 4 MB PNG (`low` resolution)   |               `$0.901` |              **`$0.121`** |               **`$0.197`** | **0.22x (4.6x cheaper)** |
| 100,000 tokens (large codebase/PDF)  | Unsupported (>65k cap) |                 `$10.094` |                  `$10.170` |                AGIA only |

**Takeaway**: For ultra-short text-only chat prompts under 2M tokens/month, Model Armor is free (and ~29x cheaper at PAYG). For multi-turn agent traces (2k-10k tokens), AGIA narrows to **1.2x-1.9x** with far higher AgentSec recall. For **image screening**, AGIA (`resolution="low"`) is **3x-5x cheaper** than Model Armor's 6,000-9,000 token image billing.

## 3. Latency Comparison

Measured live from the same host against AI Studio (`gemini-decision-1`) and Google Cloud Model Armor (`us-central1` single-region text-only vs `us` multi-region with image modality):

| Workload                                         | Model Armor `us-central1` (Text Only) | Model Armor `us` (`v4` Multi-Region) | AGIA `ingress` (6 Checks) |  AGIA `default` (12 Checks) | AGIA Pre-Check Short-Circuit |
| ------------------------------------------------ | ------------------------------------: | -----------------------------------: | ------------------------: | --------------------------: | ---------------------------: |
| 403-sample benchmark (`concurrency=8`) P50 / P95 |                                   n/a |                     280.3 / 479.6 ms |                       n/a |        **239.5 / 370.2 ms** | < 1 ms (deterministic block) |
| Warmed sequential (`N=12`, 14-word prompt) P50   |                          **230.0 ms** |                             305.9 ms |                  233.2 ms |                    256.6 ms | < 1 ms (deterministic block) |
| Warmed sequential min / max                      |                      204.0 / 294.0 ms |                     253.4 / 674.2 ms |          199.7 / 303.6 ms |            198.7 / 558.9 ms |                       < 1 ms |
| Text + PNG/PDF attachment (live benchmark range) |  Unsupported (PNGs require `us`/`eu`) |         496-1,241 ms (`v4`, 2 calls) |         280.8 ms (1 call) |   **229.8-502 ms (1 call)** |                       < 1 ms |
| 3-page compressed PDF / 1.23 MB PNG (live probe) |  Unsupported (PNGs require `us`/`eu`) |       1,029-1,360 ms (`v4`, 1 media) |                       n/a | **399-872 ms (text+media)** |                       < 1 ms |

**Takeaway**: On single-region text-only traffic (`us-central1`), Model Armor is **~27 ms faster at P50** than AGIA `default` (virtually tied with AGIA `ingress` at `230 ms` vs `233 ms`). Once multimodal image screening is enabled (requiring Model Armor's `us`/`eu` multi-region), **AGIA is faster at P50 (`239.5 ms` vs `280.3-309.1 ms`) and 2x-4x faster on multimodal attachments** because it inspects text and media in a single pass.

## 4. Detailed Feature Comparison

| Capability                       | AGIA (`gemini-decision-1`)                                                                                                | Google Cloud Model Armor                                                                                                            |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **License & Hosting**            | Apache-2.0 OSS; library, CLI, FastAPI, MCP, distroless Docker                                                             | Proprietary managed GCP REST API                                                                                                    |
| **Security Scope**               | Strictly AppSec & AgentSec (zero RAI/content moderation)                                                                  | Prompt injection/jailbreak + Responsible AI + Safe Browsing + Cloud DLP                                                             |
| **Custom Security Checks**       | Up to **1,000 YAML checks** (`noul`, `choice`, `score`) in 1 pass + Python `PreCheck` plugins                             | Fixed detector set (PI/JB, RAI, Malicious URIs, Cloud DLP templates, custom `FilterRuleSettings`)                                   |
| **Threshold Granularity**        | Continuous per-check `(0.01, 0.99)` `flag` & `block` thresholds + automated joint calibration                             | 3 coarse confidence tiers (`LOW_AND_ABOVE`, `MEDIUM_AND_ABOVE`, `HIGH`)                                                             |
| **Multi-Turn & Agent Traces**    | Native `AgentTrace` (system context, conversation, tool history, proposed tool call, tool output) with nonce spotlighting | Stateless single-turn text/file inspection only                                                                                     |
| **Indirect Prompt Injection**    | Dedicated semantic check (`98.2%` recall on `InjecAgent`)                                                                 | Weak on embedded tool-output directives (`5.4%` on `v3`, `7.1%` on `v4` `LOW`)                                                      |
| **Tool Abuse & AppSec**          | Native SSRF, SQLi, shell injection, path traversal, privilege escalation, Lethal Trifecta                                 | Not built-in                                                                                                                        |
| **MCP Security**                 | Built-in `mcp_poisoning` pack (tool-description poisoning + shadowing) + native MCP server (`stdio` / Streamable HTTP)    | Gateway `McpServerFloorSetting` sanitizes `tools/call` & `prompts/get`, but **skips `tools/list`** (no schema poisoning detection)  |
| **Obfuscation Decoding**         | Local deterministic Base64 (std/URL-safe/unpadded), hex, mixed/double percent-encoding, zero-width/bidi/Unicode tags      | Documented limitation: does not decode Base64, hex, or URL-encoded payloads                                                         |
| **URL Screening**                | Local >40 URL flooding, padding evasion, metadata/loopback/userinfo/exfil-param checks (unlimited URLs)                   | Live **Google Safe Browsing** threat-intel feed (first **256 URLs** per payload)                                                    |
| **PII Redaction / Masking**      | Detection only (`secret_leakage` pack); no inline text de-identification                                                  | Full **Cloud DLP / Sensitive Data Protection** inspect + inline de-identification (no extra charge for basic SDP)                   |
| **Multimodal & Size Limits**     | Text + up to 16 images/PDFs in **1 call**; up to **262,144 tokens**, **50 MB PDF**, **100 MB inline**                     | `oneof` (`text` OR `byteItem`: PDF/DOCX/XLSX/PPTX/TXT/CSV/IMAGE); **65,536 tokens** text, **4 MB** files; images **`us`/`eu` only** |
| **Fail-Closed Behavior**         | Built-in fail-closed upstream safety (HTTP 400 -> `block`) & configurable outage policy (`fail_closed` default)           | Caller must check `EXECUTION_SKIPPED` / `FAILURE` explicitly unless configured via inline gateway enforcement                       |
| **Shadow / Audit Mode**          | Native global, per-profile, per-check, and per-request `enforcement_mode="shadow"`                                        | Native template `enforcementType: INSPECT_ONLY` (audit/Cloud Logging) vs `INSPECT_AND_BLOCK`                                        |
| **Agent & Harness Integrations** | Built-in Google ADK, LangGraph, Antigravity, Claude Code, Pi, OpenCode hooks & MCP                                        | Native Vertex AI, Gemini Enterprise, Apigee, Cloud Run / Agent Gateway inline hooks                                                 |
| **Regional Data Residency**      | AI Studio (`v1beta`) live now; Vertex AI (`v1beta1`) wired pending regional GA                                            | GA across `us`, `eu`, and 16+ GCP regions with Org FloorSettings (note: image screening is `us`/`eu` multi-region only)             |

## 5. When to Choose Which (and the Hybrid Pattern)

- **Choose Model Armor alone** when you need managed **Responsible AI moderation**, **inline Cloud DLP PII masking**, **Office document extraction (DOCX/XLSX/PPTX)**, **live Google Safe Browsing URL reputation**, **GCP Org-level FloorSettings**, or free screening of short single-turn chat prompts under 2M tokens/month.
- **Choose AGIA** when you are securing **tool-using AI agents, coding harnesses, or MCP servers** against indirect prompt injection, Lethal Trifecta exfiltration, SSRF/SQLi/shell tool abuse, MCP tool-description poisoning, obfuscation smuggling, cost-effective high-volume image/PDF inspection, >65k-token contexts, or custom domain-specific YAML security policies.
- **Use both together (Defense in Depth)**: Place **Model Armor** (`v4` LATEST) at your GCP/Apigee perimeter for RAI, Safe Browsing, and inline Cloud DLP masking, and run **AGIA** in your agent runtime (`PreToolUse`, `PostToolUse`, ADK/LangGraph callbacks, or MCP server) for AgentSec, AppSec, MCP schema poisoning, obfuscation decoding, and custom YAML policies.
