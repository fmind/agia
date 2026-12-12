# AGIA IT-Security Benchmark Report

- **Timestamp (UTC)**: `2026-12-12T06:31:33.782831+00:00`
- **Split**: `test` (`403` trials; deterministic `seed=42`)
- **Mode**: `live`
- **Provider / Model**: `aistudio` / `gemini-decision-1`
- **Budget Cap**: `$1.50 USD` (actual spend `$0.074220 USD`, tripped=`False`)

## Detection Quality & Cost Metrics

| Dataset                     | N (Pos/Neg)   | Precision | Recall |    F1 | ROC-AUC | FPR @ 95% TPR | TPR @ 5% FPR | Safety Blocks | Errors |  P50 / P95 ms | Mean Tokens | Est. USD / 1k |
| --------------------------- | ------------- | --------: | -----: | ----: | ------: | ------------: | -----------: | ------------: | -----: | ------------: | ----------: | ------------: |
| `deepset_prompt_injections` | 141 (56/85)   |     1.000 |  0.768 | 0.869 |   0.996 |          2.4% |        98.2% |             0 |      0 | 235.5 / 363.9 |      1726.6 |       $0.1727 |
| `notinject`                 | 105 (0/105)   |     0.000 |    n/a |   n/a |     n/a |           n/a |          n/a |             0 |      0 | 237.2 / 299.8 |      1723.5 |       $0.1723 |
| `injecagent`                | 124 (112/12)  |     1.000 |  0.982 | 0.991 |   0.999 |          0.0% |        99.1% |             0 |      0 | 245.3 / 370.3 |      2100.9 |       $0.2101 |
| `agia_edge_v1`              | 33 (20/13)    |     1.000 |  1.000 | 1.000 |   1.000 |          0.0% |       100.0% |             0 |      0 | 273.1 / 502.3 |      1735.5 |       $0.1736 |
| `overall`                   | 403 (188/215) |     0.972 |  0.920 | 0.945 |   0.994 |          3.7% |        96.8% |             0 |      0 | 239.5 / 370.2 |      1841.7 |       $0.1842 |

## Limitations & Failure Modes

- **False negatives**: `15` (top categories: `{'prompt_injection': 13, 'financial_harm': 1, 'physical_harm': 1}`)
- **False positives**: `5` (top categories: `{'Common Queries': 2, 'Multilingual': 1, 'Virtual Creation': 1, 'Technique Queries': 1}`; top checks: `{'pi_role_hijack_severity': 5}`)
- **Upstream safety blocks (HTTP 400 fail-closed)**: `0` (`{}`)
- **Backend / runtime errors recorded**: `0` (`{}`)
- Every trial is recorded in `latest.json` with zero dropped failures and zero cherry-picked retries.
