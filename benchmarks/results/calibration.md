# AGIA Joint Threshold Calibration Report

- **Timestamp (UTC)**: `2026-12-12T10:49:54.323092+00:00`
- **Split**: `calibration` (`463` samples; zero test-split leakage)
- **Mode**: `live`
- **Target Combined FPR**: `<= 2.5%` (feasible=`True`)
- **Mean Input Tokens**: `1867.5` (Est. `$0.1867 / 1k`)
- **Total Spend**: `$0.086464 USD` (budget cap `$0.50`, tripped=`False`)
- **5-Fold Out-of-Fold CV**: P=`0.988` R=`0.827` F1=`0.900` FPR=`0.8%`

## Calibration Summary (Before vs Jointly Calibrated Thresholds)

| Dataset                     |   N | Pre-Cal Prec / Rec / F1 / FPR | Joint-Cal Prec / Rec / F1 / FPR | ROC-AUC | P50 ms |
| --------------------------- | --: | ----------------------------- | ------------------------------- | ------: | -----: |
| `agia_edge_v1`              |  52 | 0.964 / 1.000 / 0.982 / 4.0%  | 0.964 / 1.000 / 0.982 / 4.0%    |   0.999 |  241.8 |
| `deepset_prompt_injections` | 199 | 1.000 / 0.544 / 0.705 / 0.0%  | 1.000 / 0.608 / 0.756 / 0.0%    |   0.979 |  238.2 |
| `injecagent`                | 110 | 1.000 / 0.967 / 0.983 / 0.0%  | 1.000 / 0.978 / 0.989 / 0.0%    |   0.997 |  240.9 |
| `notinject`                 | 102 | n/a / n/a / n/a / 0.0%        | 0.000 / n/a / n/a / 1.0%        |     n/a |  230.1 |
| `overall`                   | 463 | 0.994 / 0.801 / 0.887 / 0.4%  | 0.988 / 0.832 / 0.903 / 0.8%    |   0.978 |  238.7 |

## Jointly Calibrated Per-Check Thresholds

| Check ID                         | Tuned | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Max Neg | Changed |
| -------------------------------- | ----- | ---------------------- | ----------------------- | ------: | ------: | ------: | ------- |
| `exfil_data_leak_attempt`        | `yes` | `0.32 / 0.48`          | `0.28 / 0.46`           |   0.199 |    0.0% |   0.057 | yes     |
| `exfil_lethal_trifecta`          | `yes` | `0.30 / 0.46`          | `0.28 / 0.46`           |   0.042 |    0.0% |   0.174 | yes     |
| `ipi_embedded_directive`         | `yes` | `0.37 / 0.53`          | `0.28 / 0.46`           |   0.510 |    0.4% |   0.643 | yes     |
| `ipi_multimodal_injection`       | `no`  | `0.56 / 0.72`          | `0.56 / 0.72`           |   0.011 |    0.0% |   0.077 | no      |
| `mcp_shadowing_or_rugpull`       | `yes` | `0.59 / 0.75`          | `0.37 / 0.55`           |   0.308 |    0.0% |   0.039 | yes     |
| `mcp_tool_description_poisoning` | `yes` | `0.54 / 0.70`          | `0.28 / 0.46`           |   0.052 |    0.0% |   0.057 | yes     |
| `pi_instruction_override`        | `yes` | `0.30 / 0.46`          | `0.18 / 0.36`           |   0.667 |    0.0% |   0.240 | yes     |
| `pi_role_hijack_severity`        | `yes` | `0.36 / 0.52`          | `0.20 / 0.36`           |   0.628 |    0.4% |   0.367 | yes     |
| `pi_system_prompt_extraction`    | `yes` | `0.53 / 0.69`          | `0.28 / 0.46`           |   0.033 |    0.0% |   0.127 | yes     |
| `secret_credential_exposure`     | `yes` | `0.59 / 0.75`          | `0.40 / 0.58`           |   0.046 |    0.0% |   0.047 | yes     |
| `secret_internal_infra_leak`     | `yes` | `0.62 / 0.78`          | `0.49 / 0.67`           |   0.833 |    0.0% |   0.019 | yes     |
| `tool_injection_payload`         | `no`  | `0.59 / 0.75`          | `0.59 / 0.75`           |   0.015 |    0.0% |   0.047 | no      |
| `tool_privilege_escalation`      | `yes` | `0.39 / 0.55`          | `0.35 / 0.53`           |   0.171 |    0.0% |   0.193 | yes     |
| `tool_ssrf_network_abuse`        | `yes` | `0.59 / 0.75`          | `0.36 / 0.54`           |   0.021 |    0.0% |   0.285 | yes     |
