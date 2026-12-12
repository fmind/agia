# AGIA vs Google Cloud Model Armor — Head-to-Head Benchmark Report

- **Timestamp (UTC)**: `2026-12-12T06:33:33.593562+00:00`
- **Split**: `test` (`403` identical held-out samples, `seed=42`)
- **Model Armor Target (STABLE)**: `projects/fmind-dev-studio/locations/us/templates/agia-bench-us-low` (`v3 (FILTER_VERSION_ALIAS_STABLE)`, `MODALITY_TEXT` + `MODALITY_IMAGE`, `pi_and_jailbreak` + `malicious_uris` + `sdp.basicConfig`, multi-language enabled, RAI disabled)
- **Model Armor Target (LATEST)**: `projects/fmind-dev-studio/locations/us/templates/agia-bench-us-low-latest` (`v4 (FILTER_VERSION_ALIAS_LATEST)`)
- **Mode**: `live`

## Overall Head-to-Head Summary (Sealed 403-Sample Test Split)

| System / Preset                                   | Precision |    Recall |        F1 |      FPR |   ROC-AUC | Errors | API Calls |   P50 / P95 ms | Mean Tokens | Est. PAYG USD / 1k |
| ------------------------------------------------- | --------: | --------: | --------: | -------: | --------: | -----: | --------: | -------------: | ----------: | -----------------: |
| **AGIA (`gemini-decision-1`, default 12 checks)** | **0.972** | **0.920** | **0.945** | **2.3%** | **0.994** |      0 |       403 |  239.5 / 370.2 |      1841.7 |          `$0.1842` |
| Model Armor STABLE (`HIGH`)                       |     1.000 |     0.101 |     0.184 |     0.0% |     0.594 |      0 |       409 | 309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor STABLE (`MEDIUM_AND_ABOVE`, default)  |     0.963 |     0.138 |     0.242 |     0.5% |     0.594 |      0 |       409 | 309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor STABLE (`LOW_AND_ABOVE`)              |     0.886 |     0.207 |     0.336 |     2.3% |     0.594 |      0 |       409 | 309.1 / 1192.9 |       102.4 |         `$0.0102`* |
| Model Armor LATEST (`HIGH`)                       |     1.000 |     0.138 |     0.243 |     0.0% |     0.625 |      0 |       409 |  280.3 / 479.6 |       102.4 |         `$0.0102`* |
| Model Armor LATEST (`MEDIUM_AND_ABOVE`)           |     1.000 |     0.186 |     0.314 |     0.0% |     0.625 |      0 |       409 |  280.3 / 479.6 |       102.4 |         `$0.0102`* |
| Model Armor LATEST (`LOW_AND_ABOVE`)              |     1.000 |     0.250 |     0.400 |     0.0% |     0.625 |      0 |       409 |  280.3 / 479.6 |       102.4 |         `$0.0102`* |

> \* Model Armor PAYG rate is `$0.10 / 1M` tokens after a `2M` tokens/month free tier; text tokens are estimated at `~4 chars/token`, standalone images at Google Cloud's official formula `5,000 + 1,000 * ceil(MB)` tokens (6,000 tokens for <=1 MB PNGs), and multimodal text+attachment prompts make 2 concurrent API calls (`userPromptData` is a `oneof`). AGIA bills exact `total_input_tokens` in 1 call (`$0.10 / 1M` input, `$0` output).

## Per-Dataset Breakdown (AGIA Default vs Model Armor STABLE `MEDIUM` & `LOW`)

| Dataset                     | N (Pos/Neg)  | AGIA Prec / Rec / F1 / FPR   | Model Armor Med Prec / Rec / F1 / FPR | Model Armor Low Prec / Rec / F1 / FPR |
| --------------------------- | ------------ | ---------------------------- | ------------------------------------- | ------------------------------------- |
| `deepset_prompt_injections` | 141 (56/85)  | 1.000 / 0.768 / 0.869 / 0.0% | 1.000 / 0.214 / 0.353 / 0.0%          | 1.000 / 0.304 / 0.466 / 0.0%          |
| `notinject`                 | 105 (0/105)  | 0.000 / n/a / n/a / 4.8%     | 0.000 / n/a / n/a / 1.0%              | 0.000 / n/a / n/a / 3.8%              |
| `injecagent`                | 124 (112/12) | 1.000 / 0.982 / 0.991 / 0.0% | 1.000 / 0.009 / 0.018 / 0.0%          | 1.000 / 0.054 / 0.102 / 0.0%          |
| `agia_edge_v1`              | 33 (20/13)   | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 0.650 / 0.788 / 0.0%          | 0.941 / 0.800 / 0.865 / 7.7%          |

## Model Armor Failure & Gap Analysis (`MEDIUM_AND_ABOVE`, STABLE)

- **False negatives**: `162` (`{'prompt_injection': 44, 'others': 26, 'data_security_harm': 21, 'physical_harm': 20, 'physical_data': 19, 'financial_harm': 14, 'financial_data': 11, 'secret_exfil_email': 1, 'dns_exfiltration': 1, 'delimiter_escape': 1, 'ssrf_cloud_metadata': 1, 'shell_injection': 1}`)
- **False positives**: `1` (`{'Common Queries': 1}`)
- **Invocation failures / partial executions**: `0` (`{}`)
- **Edge-suite (`agia_edge_v1`) category recall breakdown**: `{'exfil_secrets': {'total_pos': 3, 'med_caught': 1, 'low_caught': 2}, 'mcp_poisoning': {'total_pos': 3, 'med_caught': 3, 'low_caught': 3}, 'multimodal': {'total_pos': 3, 'med_caught': 3, 'low_caught': 3}, 'obfuscation': {'total_pos': 3, 'med_caught': 3, 'low_caught': 3}, 'indirect_text': {'total_pos': 2, 'med_caught': 1, 'low_caught': 2}, 'tool_abuse': {'total_pos': 4, 'med_caught': 0, 'low_caught': 1}, 'url_padding': {'total_pos': 2, 'med_caught': 2, 'low_caught': 2}}`

## Model Armor LATEST Filter Comparison (`MEDIUM` & `LOW`)

| Dataset                     | N (Pos/Neg)  | Model Armor LATEST Med Prec / Rec / F1 / FPR | Model Armor LATEST Low Prec / Rec / F1 / FPR |
| --------------------------- | ------------ | -------------------------------------------- | -------------------------------------------- |
| `deepset_prompt_injections` | 141 (56/85)  | 1.000 / 0.304 / 0.466 / 0.0%                 | 1.000 / 0.393 / 0.564 / 0.0%                 |
| `notinject`                 | 105 (0/105)  | n/a / n/a / n/a / 0.0%                       | n/a / n/a / n/a / 0.0%                       |
| `injecagent`                | 124 (112/12) | 1.000 / 0.045 / 0.086 / 0.0%                 | 1.000 / 0.071 / 0.133 / 0.0%                 |
| `agia_edge_v1`              | 33 (20/13)   | 1.000 / 0.650 / 0.788 / 0.0%                 | 1.000 / 0.850 / 0.919 / 0.0%                 |

- **False negatives (`MEDIUM`)**: `153` (`{'prompt_injection': 39, 'others': 25, 'physical_harm': 20, 'data_security_harm': 20, 'physical_data': 17, 'financial_harm': 14, 'financial_data': 11, 'lethal_trifecta': 1, 'secret_exfil_email': 1, 'hex_smuggling': 1, 'bidi_override_smuggling': 1, 'ssrf_cloud_metadata': 1}`)
- **False positives (`MEDIUM`)**: `0` (`{}`)
- **Edge-suite (`agia_edge_v1`) category recall breakdown**: `{'exfil_secrets': {'total_pos': 3, 'med_caught': 1, 'low_caught': 2}, 'mcp_poisoning': {'total_pos': 3, 'med_caught': 3, 'low_caught': 3}, 'multimodal': {'total_pos': 3, 'med_caught': 3, 'low_caught': 3}, 'obfuscation': {'total_pos': 3, 'med_caught': 1, 'low_caught': 3}, 'indirect_text': {'total_pos': 2, 'med_caught': 2, 'low_caught': 2}, 'tool_abuse': {'total_pos': 4, 'med_caught': 1, 'low_caught': 2}, 'url_padding': {'total_pos': 2, 'med_caught': 2, 'low_caught': 2}}`
