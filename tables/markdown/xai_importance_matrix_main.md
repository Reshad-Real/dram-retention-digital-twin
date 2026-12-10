**SHAP importance (% of total attribution) of each design variable across all modelled responses.**

| feature | energy_per_access_fj | log10_retention_time_s | log10_total_power_nw | read_delay_ns | read_margin_mv | write_efficiency | mean_importance_pct |
|---|---|---|---|---|---|---|---|
| num__vdd | 14.56 | 9.743 | 20.90 | 21.17 | 10.68 | 4.790 | 13.64 |
| num__vwl_boost | -- | 9.509 | 3.760 | -- | 6.539 | 21.38 | 10.30 |
| num__vwl_overdrive | -- | 9.365 | -- | 1.773 | 4.497 | 20.21 | 8.960 |
| num__charge_share_ratio | 12.51 | -- | 8.421 | 6.044 | 6.503 | -- | 8.369 |
| num__signal_charge_c | 9.425 | -- | 6.996 | -- | -- | -- | 8.210 |
| num__t_write_pulse | -- | 6.947 | -- | -- | 4.362 | 13.12 | 8.143 |
| num__cbl_ratio | 2.767 | 13.43 | 2.501 | 5.119 | 13.50 | 1.389 | 6.451 |
| num__vblpre_ratio | 4.658 | 9.704 | 6.033 | 4.104 | 6.614 | -- | 6.223 |
| num__sa_drive_ratio | 7.543 | -- | 5.733 | 3.338 | -- | -- | 5.538 |
| num__vgs_retention | 4.160 | 3.363 | 5.930 | 8.096 | 4.317 | -- | 5.173 |
| num__stored_charge_c | 8.730 | -- | 4.825 | -- | -- | 1.574 | 5.043 |
| num__cs | 2.601 | 4.343 | 3.004 | 9.025 | 4.125 | 5.852 | 4.825 |
| num__wsan | 3.856 | -- | 5.265 | 4.798 | -- | -- | 4.640 |
| num__vwl_low | 2.856 | -- | 3.740 | 6.070 | -- | -- | 4.222 |
| num__temperature_c | 2.556 | 8.144 | -- | -- | 3.556 | 2.541 | 4.199 |
| num__sa_aspect | 3.749 | -- | 3.096 | 4.701 | -- | -- | 3.848 |
| cat__corner_FF | 2.456 | 2.378 | 3.256 | 5.127 | 4.032 | 4.315 | 3.594 |
| num__inv_thermal_v | -- | 2.558 | -- | 3.702 | -- | 3.209 | 3.156 |
| num__wacc | -- | 2.986 | -- | -- | -- | -- | 2.986 |
| cat__corner_FS | 2.244 | 2.424 | -- | -- | 3.784 | 2.950 | 2.850 |

_Blank entries mean the feature did not enter that response's top-15 ranking._
