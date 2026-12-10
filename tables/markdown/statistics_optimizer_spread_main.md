**Distribution of the spread indicator across independent optimisation runs.**

| indicator | group | n | mean | std | median | iqr | min | max | mean_ci_low | mean_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| spread | bayesian | 31 | 1.481 | 0.09273 | 1.474 | 0.1276 | 1.272 | 1.708 | 1.450 | 1.513 |
| spread | de | 31 | 0.9464 | 0.1637 | 0.9381 | 0.1514 | 0.5711 | 1.386 | 0.8906 | 1.003 |
| spread | moead | 31 | 0.03653 | 0.01800 | 0.03254 | 0.01895 | 0.01794 | 0.08429 | 0.03069 | 0.04295 |
| spread | nsga2 | 31 | 1.516 | 0.05158 | 1.504 | 0.06492 | 1.378 | 1.650 | 1.498 | 1.534 |
| spread | nsga3 | 31 | 1.254 | 0.1159 | 1.281 | 0.1355 | 0.9257 | 1.463 | 1.212 | 1.292 |
| spread | pso | 31 | 0.9817 | 0.1742 | 1.015 | 0.2009 | 0.5980 | 1.366 | 0.9195 | 1.041 |

_Friedman p = 5.256e-29; Kendall's W = 0.9194. Higher is better. mean_ci_* are 95 % percentile-bootstrap intervals._
