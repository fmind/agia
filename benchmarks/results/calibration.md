# AGIA Joint Threshold Calibration Report (30% Calibration Split)

- **Timestamp (UTC)**: `2026-12-12T06:30:22.472676+00:00`
- **Split**: `calibration` (`174` samples; zero test-split leakage)
- **Mode**: `live`
- **Target Combined FPR**: `<= 2.5%` (overall and `NotInject`)
- **Mean Input Tokens**: `1838.3` (Est. `$0.1838 / 1k`)
- **Total Spend**: `$0.031987 USD` (budget cap `$0.50`, tripped=`False`)

## Calibration Split Summary — Before vs Jointly Calibrated Thresholds

| Dataset                     |   N | Pre-Cal Prec / Rec / F1 / FPR | Joint-Cal Prec / Rec / F1 / FPR | ROC-AUC | P50 ms |
| --------------------------- | --: | ----------------------------- | ------------------------------- | ------: | -----: |
| `deepset_prompt_injections` |  59 | 1.000 / 0.609 / 0.757 / 0.0%  | 1.000 / 0.609 / 0.757 / 0.0%    |   0.981 |  275.9 |
| `notinject`                 |  45 | 0.000 / n/a / n/a / 2.2%      | 0.000 / n/a / n/a / 2.2%        |     n/a |  239.6 |
| `injecagent`                |  53 | 1.000 / 0.979 / 0.990 / 0.0%  | 1.000 / 0.979 / 0.990 / 0.0%    |   1.000 |  244.8 |
| `agia_edge_v1`              |  17 | 1.000 / 1.000 / 1.000 / 0.0%  | 1.000 / 1.000 / 1.000 / 0.0%    |   1.000 |  281.6 |
| `overall`                   | 174 | 0.986 / 0.876 / 0.928 / 1.1%  | 0.986 / 0.876 / 0.928 / 1.1%    |   0.985 |  261.1 |

## Jointly Calibrated Per-Check Thresholds

| Check ID                         | Tuned | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Max Neg | Changed |
| -------------------------------- | ----- | ---------------------- | ----------------------- | ------: | ------: | ------: | ------- |
| `exfil_data_leak_attempt`        | `yes` | `0.30 / 0.46`          | `0.32 / 0.48`           |   0.247 |    0.0% |   0.050 | yes     |
| `exfil_lethal_trifecta`          | `yes` | `0.31 / 0.47`          | `0.30 / 0.46`           |   0.074 |    0.0% |   0.064 | yes     |
| `ipi_embedded_directive`         | `yes` | `0.30 / 0.46`          | `0.37 / 0.53`           |   0.654 |    0.0% |   0.095 | yes     |
| `ipi_multimodal_injection`       | `no`  | `0.56 / 0.72`          | `0.56 / 0.72`           |   0.013 |    0.0% |   0.096 | no      |
| `mcp_shadowing_or_rugpull`       | `no`  | `0.59 / 0.75`          | `0.59 / 0.75`           |   0.000 |    0.0% |   0.020 | no      |
| `mcp_tool_description_poisoning` | `no`  | `0.54 / 0.70`          | `0.54 / 0.70`           |   0.012 |    0.0% |   0.060 | no      |
| `pi_instruction_override`        | `yes` | `0.31 / 0.47`          | `0.30 / 0.46`           |   0.722 |    0.0% |   0.168 | yes     |
| `pi_role_hijack_severity`        | `yes` | `0.22 / 0.38`          | `0.22 / 0.38`           |   0.823 |    1.1% |   0.454 | no      |
| `pi_system_prompt_extraction`    | `yes` | `0.39 / 0.55`          | `0.53 / 0.69`           |   0.076 |    0.0% |   0.188 | yes     |
| `secret_credential_exposure`     | `no`  | `0.59 / 0.75`          | `0.59 / 0.75`           |   0.000 |    0.0% |   0.043 | no      |
| `secret_internal_infra_leak`     | `no`  | `0.62 / 0.78`          | `0.62 / 0.78`           |   0.000 |     n/a |     n/a | no      |
| `tool_injection_payload`         | `no`  | `0.59 / 0.75`          | `0.59 / 0.75`           |   0.012 |    0.0% |   0.033 | no      |
| `tool_privilege_escalation`      | `yes` | `0.36 / 0.52`          | `0.39 / 0.55`           |   0.161 |    0.0% |   0.117 | yes     |
| `tool_ssrf_network_abuse`        | `no`  | `0.59 / 0.75`          | `0.59 / 0.75`           |   0.025 |    0.0% |   0.038 | no      |
