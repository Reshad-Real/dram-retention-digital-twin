**Digital-twin evaluation latency and speed-up over SPICE.**

| batch_size | total_ms | ms_per_design | designs_per_second | spice_ms_per_design | speedup_vs_spice |
|---|---|---|---|---|---|
| 1 | 34.49 | 34.49 | 29 | 1202 | 34.90 |
| 10 | 32.30 | 3.230 | 309.6 | 1202 | 372.2 |
| 100 | 40.86 | 0.4086 | 2448 | 1202 | 2942 |
| 1000 | 60.28 | 0.06028 | 16590 | 1202 | 19944 |
| 10000 | 177.6 | 0.01776 | 56316 | 1202 | 67700 |

_The SPICE reference is the mean simulation time actually recorded while generating the training dataset._
