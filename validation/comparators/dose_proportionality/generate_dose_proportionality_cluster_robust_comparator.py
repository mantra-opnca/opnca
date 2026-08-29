#!/usr/bin/env python3
"""Independent, dependency-free (no statsmodels -- confirmed unavailable in this
environment) re-derivation of the exact uncorrected Liang-Zeger cluster-robust
sandwich formula opnca-ml's fit_power_model implements
(crates/opnca-ml/src/dose_proportionality/power_model.rs, cluster-robust branch),
as a secondary independent cross-check alongside the primary R sandwich::vcovCL
comparator (generate_dose_proportionality_comparator.R). Written from the formula,
not from the Rust source, using the identical repeated-subject dataset."""

import json
import math
import sys

subject_id = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6]
dose = [10.0, 25.0, 50.0, 100.0] * 6
metric_value = [
    71.3399, 165.3281, 327.4783, 610.8868,
    60.7919, 152.6171, 286.123, 566.7463,
    69.2315, 160.4419, 322.6028, 604.8084,
    63.2728, 154.9236, 290.4472, 581.0935,
    68.2008, 158.8455, 313.0684, 589.8756,
    63.2728, 155.7001, 296.3146, 578.1953,
]

x = [math.log(d) for d in dose]
y = [math.log(v) for v in metric_value]
n = len(x)

mean_x = sum(x) / n
mean_y = sum(y) / n
s_xx = sum((xi - mean_x) ** 2 for xi in x)
s_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))

beta = s_xy / s_xx
alpha = mean_y - beta * mean_x

residuals = [yi - (alpha + beta * xi) for xi, yi in zip(x, y)]
rss = sum(e * e for e in residuals)
residual_df = n - 2
sigma_sq = rss / residual_df

clusters = {}
for sid, xi, e in zip(subject_id, x, residuals):
    clusters.setdefault(sid, []).append((xi, e))

meat = 0.0
for points in clusters.values():
    cluster_score = sum((xi - mean_x) * e for xi, e in points)
    meat += cluster_score * cluster_score

cluster_var = meat / (s_xx * s_xx)
naive_var = sigma_sq / s_xx
se_beta_cr0_python = math.sqrt(cluster_var)
se_beta_naive_python = math.sqrt(naive_var)
se_beta_floored_python = math.sqrt(max(cluster_var, naive_var))

result = {
    "comparator": {
        "package": "independent NumPy/pure-Python re-derivation (no statsmodels)",
        "role": "secondary independent cross-check of the CR0 Liang-Zeger sandwich formula and the naive-variance floor",
        "formula": "meat = sum_cluster (sum_i (x_i - mean_x) * resid_i)^2; var = meat / s_xx^2, floored at naive OLS variance sigma_sq / s_xx",
    },
    "alpha_intercept": alpha,
    "beta_slope": beta,
    "se_beta_cr0_python": se_beta_cr0_python,
    "se_beta_naive_python": se_beta_naive_python,
    "se_beta_floored_python": se_beta_floored_python,
    "residual_df": residual_df,
}

output = sys.argv[1] if len(sys.argv) > 1 else "validation/comparators/dose_proportionality/dose_proportionality_cluster_robust_python.json"
with open(output, "w") as f:
    json.dump(result, f, indent=2)
    f.write("\n")

print(f"wrote {output}")
print(f"alpha={alpha} beta={beta} se(CR0 python)={se_beta_cr0_python} se(naive python)={se_beta_naive_python}")
