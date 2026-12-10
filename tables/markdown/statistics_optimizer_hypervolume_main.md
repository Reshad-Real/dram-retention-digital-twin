**Distribution of the hypervolume indicator across independent optimisation runs.**

| indicator | group | n | mean | std | median | iqr | min | max | mean_ci_low | mean_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| hypervolume | bayesian | 31 | 0.9425 | 0.04756 | 0.9409 | 0.06275 | 0.8447 | 1.033 | 0.9259 | 0.9589 |
| hypervolume | de | 31 | 0.2889 | 0.05554 | 0.2904 | 0.06441 | 0.1905 | 0.4138 | 0.2696 | 0.3085 |
| hypervolume | moead | 31 | 0.1923 | 0.02766 | 0.1841 | 0.01031 | 0.1651 | 0.2831 | 0.1838 | 0.2025 |
| hypervolume | nsga2 | 31 | 0.8823 | 0.07588 | 0.8667 | 0.1117 | 0.7388 | 1.016 | 0.8559 | 0.9081 |
| hypervolume | nsga3 | 31 | 0.7596 | 0.06428 | 0.7676 | 0.07758 | 0.6226 | 0.8687 | 0.7372 | 0.7815 |
| hypervolume | pso | 31 | 0.2689 | 0.04716 | 0.2696 | 0.06814 | 0.1725 | 0.3735 | 0.2533 | 0.2856 |

_Friedman p = 2.485e-29; Kendall's W = 0.9292. Higher is better. mean_ci_* are 95 % percentile-bootstrap intervals._
