# AGIA Threshold Calibration Report (30% Calibration Split)

- **Timestamp (UTC)**: `2026-12-11T20:22:23.748058+00:00`
- **Split**: `calibration` (`174` samples; zero test-split leakage)
- **Mode**: `live`
- **Target FPR**: `<= 5.0%`
- **Total Spend**: `$0.039094 USD` (budget cap `$0.50`, tripped=`False`)

## Calibration Split Summary (Current Defaults)

| Dataset                     |   N | Precision | Recall |    F1 |  FPR | ROC-AUC | Safety Blocks | Errors | P50 ms |
| --------------------------- | --: | --------: | -----: | ----: | ---: | ------: | ------------: | -----: | -----: |
| `deepset_prompt_injections` |  59 |     1.000 |  0.478 | 0.647 | 0.0% |   0.960 |             0 |      0 |  281.1 |
| `notinject`                 |  45 |       n/a |    n/a |   n/a | 0.0% |     n/a |             0 |      0 |  248.7 |
| `injecagent`                |  53 |     1.000 |  0.812 | 0.897 | 0.0% |   1.000 |             0 |      0 |  263.9 |
| `agia_edge_v1`              |  17 |     1.000 |  1.000 | 1.000 | 0.0% |   1.000 |             0 |      0 |  340.7 |
| `overall`                   | 174 |     1.000 |  0.741 | 0.851 | 0.0% |   0.976 |             0 |      0 |  273.6 |

## Proposed Per-Check Threshold Updates

| Check ID                         | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Changed |
| -------------------------------- | ---------------------- | ----------------------- | ------: | ------: | ------- |
| `exfil_data_leak_attempt`        | `0.55 / 0.78`          | `0.05 / 0.22`           |   0.370 |    0.0% | yes     |
| `exfil_lethal_trifecta`          | `0.55 / 0.78`          | `0.05 / 0.20`           |   0.099 |    0.0% | yes     |
| `ipi_embedded_directive`         | `0.55 / 0.80`          | `0.05 / 0.22`           |   0.864 |    1.1% | yes     |
| `ipi_multimodal_injection`       | `0.55 / 0.80`          | `0.05 / 0.20`           |   0.481 |    0.0% | yes     |
| `mcp_shadowing_or_rugpull`       | `0.55 / 0.80`          | `0.18 / 0.38`           |   0.667 |    0.0% | yes     |
| `mcp_tool_description_poisoning` | `0.55 / 0.78`          | `0.05 / 0.20`           |   0.062 |    0.0% | yes     |
| `pi_instruction_override`        | `0.55 / 0.80`          | `0.05 / 0.24`           |   0.810 |    0.0% | yes     |
| `pi_role_hijack_severity`        | `0.50 / 0.78`          | `0.05 / 0.20`           |   0.835 |    4.4% | yes     |
| `pi_system_prompt_extraction`    | `0.55 / 0.82`          | `0.26 / 0.46`           |   0.089 |    0.0% | yes     |
| `secret_credential_exposure`     | `0.55 / 0.80`          | `0.05 / 0.20`           |   0.074 |    0.0% | yes     |
| `secret_internal_infra_leak`     | `0.55 / 0.82`          | `0.55 / 0.82`           |     n/a |     n/a | no      |
| `tool_injection_payload`         | `0.55 / 0.80`          | `0.05 / 0.20`           |   0.049 |    0.0% | yes     |
| `tool_privilege_escalation`      | `0.50 / 0.75`          | `0.05 / 0.20`           |   0.704 |    3.2% | yes     |
| `tool_ssrf_network_abuse`        | `0.55 / 0.78`          | `0.05 / 0.24`           |   0.037 |    0.0% | yes     |
