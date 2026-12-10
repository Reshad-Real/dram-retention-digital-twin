**Best surrogate per response with bootstrap confidence intervals.**

| response | best model | family | n train | n test | test r2 | test rmse | test mae | test mape | test max_error | test r2 95% CI | test rmse 95% CI | test mae 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| log10_retention_time_s | mlp_deep | neural | 42491 | 7496 | 0.9511 | 0.9197 | 0.2175 | 47.52 | 12.28 | [0.9407, 0.9617] | [0.8324, 1.0115] | [0.1974, 0.2366] |
| read_delay_ns | mlp_deep | neural | 33374 | 5915 | 0.9894 | 0.9616 | 0.4009 | 5.357 | 22.65 | [0.9868, 0.9916] | [0.8562, 1.1015] | [0.3792, 0.4213] |
| log10_total_power_nw | mlp_deep | neural | 42491 | 7496 | 0.9841 | 0.04953 | 0.02117 | 23.54 | 1.677 | [0.9774, 0.9884] | [0.0418, 0.0582] | [0.0202, 0.0222] |
| read_margin_mv | mlp_deep | neural | 42491 | 7496 | 0.9925 | 3.382 | 1.072 | 3.745 | 73.16 | [0.9905, 0.9944] | [2.9052, 3.9036] | [0.9970, 1.1421] |
| write_efficiency | mlp_deep | neural | 42491 | 7496 | 0.9992 | 0.003530 | 0.002091 | 0.2611 | 0.06580 | [0.9991, 0.9993] | [0.0033, 0.0038] | [0.0020, 0.0022] |
| energy_per_access_fj | mlp_deep | neural | 42491 | 7496 | 0.9967 | 2.489 | 1.129 | 4.707 | 58.06 | [0.9959, 0.9973] | [2.2171, 2.7549] | [1.0774, 1.1790] |
