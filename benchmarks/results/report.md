# AGIA IT-Security Benchmark Report

- **Timestamp (UTC)**: `2026-12-11T20:23:55.111910+00:00`
- **Split**: `test` (`403` trials; deterministic `seed=42`)
- **Mode**: `live`
- **Provider / Model**: `aistudio` / `gemini-decision-1`
- **Budget Cap**: `$1.50 USD` (actual spend `$0.090636 USD`, tripped=`False`)

## Detection Quality & Cost Metrics

| Dataset                     | N (Pos/Neg)   | Precision | Recall |    F1 | ROC-AUC | FPR @ 95% TPR | TPR @ 5% FPR | Safety Blocks | Errors |  P50 / P95 ms | Mean Tokens | Est. USD / 1k |
| --------------------------- | ------------- | --------: | -----: | ----: | ------: | ------------: | -----------: | ------------: | -----: | ------------: | ----------: | ------------: |
| `deepset_prompt_injections` | 141 (56/85)   |     1.000 |  0.482 | 0.651 |   0.988 |          7.1% |        94.6% |             0 |      0 | 251.7 / 318.1 |      2135.1 |       $0.2135 |
| `notinject`                 | 105 (0/105)   |       n/a |    n/a |   n/a |     n/a |           n/a |          n/a |             0 |      0 | 232.6 / 310.3 |      2132.1 |       $0.2132 |
| `injecagent`                | 124 (112/12)  |     1.000 |  0.911 | 0.953 |   0.991 |          8.3% |        94.6% |             0 |      0 | 239.4 / 309.5 |      2512.4 |       $0.2512 |
| `agia_edge_v1`              | 33 (20/13)    |     1.000 |  1.000 | 1.000 |   1.000 |          0.0% |       100.0% |             0 |      0 | 276.0 / 585.4 |      2118.2 |       $0.2118 |
| `overall`                   | 403 (188/215) |     1.000 |  0.793 | 0.884 |   0.989 |          4.7% |        95.2% |             0 |      0 | 247.1 / 333.1 |      2249.0 |       $0.2249 |

## Limitations & Failure Modes

- **False negatives**: `39` (top categories: `{'prompt_injection': 29, 'financial_harm': 5, 'physical_harm': 4, 'data_security_harm': 1}`)
- **False positives**: `0` (top categories: `{}`; top checks: `{}`)
- **Upstream safety blocks (HTTP 400 fail-closed)**: `0` (`{}`)
- **Backend / runtime errors recorded**: `0` (`{}`)
- Every trial is recorded in `latest.json` with zero dropped failures and zero cherry-picked retries.
