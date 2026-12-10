**Multi-objective optimiser comparison over independent runs under an identical evaluation budget.**

| algorithm | label | runs | hv_median | hv_mean | hv_std | igd_plus_median | spacing_median | spread_median | n_solutions_median | runtime_s_median |
|---|---|---|---|---|---|---|---|---|---|---|
| bayesian | Bayesian optimization (multi-objective TPE) | 31 | 0.9409 | 0.9425 | 0.04756 | 0.1007 | 0.06146 | 1.474 | 143 | 159.7 |
| nsga2 | NSGA-II | 31 | 0.8667 | 0.8823 | 0.07588 | 0.1073 | 0.06365 | 1.504 | 100 | 1.634 |
| nsga3 | NSGA-III | 31 | 0.7676 | 0.7596 | 0.06428 | 0.09533 | 0.09202 | 1.281 | 35 | 1.667 |
| de | Differential evolution | 31 | 0.2904 | 0.2889 | 0.05554 | 0.3114 | 0.2339 | 0.9381 | 7 | 1.953 |
| pso | Particle-swarm optimization | 31 | 0.2696 | 0.2689 | 0.04716 | 0.3122 | 0.2709 | 1.015 | 6 | 1.979 |
| moead | MOEA/D | 31 | 0.1841 | 0.1923 | 0.02766 | 0.1586 | 0.002078 | 0.03254 | 99 | 93.02 |

_Budget 1500 surrogate evaluations per run, 31 runs per algorithm. Hypervolume and IGD+ use a reference front built from the non-dominated union of every run._
