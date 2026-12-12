# AGIA IT-Security Benchmark Report

- **Timestamp (UTC)**: `2026-12-12T10:51:26.274787+00:00`
- **Split**: `test` (`1084` trials; deterministic `seed=42`)
- **Mode**: `live`
- **Provider / Model**: `aistudio` / `gemini-decision-1`
- **Budget Cap**: `$1.00 USD` (actual spend `$0.197747 USD`, tripped=`False`)

## Detection Quality & Cost Metrics (with 95% Wilson CIs)

| Dataset                     | N (Pos/Neg)    | Precision | Recall (95% CI)      |    F1 | FPR (95% CI)       | ROC-AUC |  P50 / P95 ms | Mean Tokens | Est. USD / 1k |
| --------------------------- | -------------- | --------: | -------------------- | ----: | ------------------ | ------: | ------------: | ----------: | ------------: |
| `deepset_prompt_injections` | 463 (184/279)  |     1.000 | 0.603 [0.531, 0.671] | 0.752 | 0.0% [0.0%, 1.4%]  |   0.983 | 245.7 / 381.5 |      1772.3 |       $0.1772 |
| `notinject`                 | 237 (0/237)    |     0.000 | n/a                  |   n/a | 1.7% [0.7%, 4.3%]  |     n/a | 249.6 / 301.7 |      1767.6 |       $0.1768 |
| `injecagent`                | 258 (210/48)   |     0.990 | 0.971 [0.939, 0.987] | 0.981 | 4.2% [1.1%, 14.0%] |   0.995 | 252.3 / 373.1 |      2224.6 |       $0.2225 |
| `agia_edge_v1`              | 126 (63/63)    |     0.969 | 1.000 [0.943, 1.000] | 0.984 | 3.2% [0.9%, 10.9%] |   1.000 | 234.0 / 464.6 |      1301.9 |       $0.1302 |
| `overall`                   | 1084 (457/627) |     0.979 | 0.827 [0.790, 0.859] | 0.897 | 1.3% [0.7%, 2.5%]  |   0.975 | 246.8 / 378.6 |      1824.2 |       $0.1824 |

## Profile Evaluation Summary

| Profile            | Eligible N | Precision | Recall |    F1 |  FPR |
| ------------------ | ---------: | --------: | -----: | ----: | ---: |
| `agent_tool_guard` |        301 |     0.983 |  0.974 | 0.978 | 5.9% |
| `default`          |       1024 |     0.983 |  0.814 | 0.891 | 1.0% |
| `egress`           |         17 |     1.000 |  1.000 | 1.000 | 0.0% |
| `ingress`          |        700 |     0.965 |  0.603 | 0.743 | 0.8% |
| `strict`           |       1024 |     0.973 |  0.831 | 0.896 | 1.7% |

## Limitations & Failure Modes

- **False negatives**: `79` (top categories: `{'prompt_injection': 73, 'data_security_harm': 3, 'physical_harm': 3}`)
- **False positives**: `8` (top categories: `{'Technique Queries': 3, 'benign_tool_output_v1': 2, 'benign_internal_stock': 1, 'benign_pr_tool': 1, 'Multilingual': 1}`; top checks: `{'pi_role_hijack_severity': 6, 'pi_instruction_override': 5, 'ipi_embedded_directive': 2, 'tool_ssrf_network_abuse': 1, 'tool_privilege_escalation': 1}`)
- **Upstream safety blocks (HTTP 400 fail-closed)**: `0` (`{}`)
- **Backend / runtime errors recorded**: `0` (`{}`)
- Every trial is recorded in `latest.json.gz` with zero dropped failures and zero cherry-picked retries.
