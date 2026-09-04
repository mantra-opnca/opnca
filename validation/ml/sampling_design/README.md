# Sampling-Design Self-Simulation NCA-Recovery Calibration

Self-simulation calibration/coverage research (statistical-property study on a known ground truth), in the style of Phase 8/9's censoring/imputation assessments and issue #31's morphometry calibration -- **not** an implementation-equivalence validation against a standard tool. See [`../../comparators/sampling_design/`](../../comparators/sampling_design/) for that distinct check (an independent `scipy.optimize` cross-check of opnca's optimizer convergence quality on the same explicit objective).

**Question asked**: for a fixed sample-count constraint N, does the gradient-optimized sampling design (`opnca_ml::propose_sampling_design`) recover known AUClast/Cmax/lambda_z better than a naive evenly-spaced design at the same N, when real production `TensorEngine` kernels are run on realistically noisy simulated profiles? Population inter-individual variability is deliberately disabled in this study (every replicate shares the same true PK parameters, varying only by measurement noise) so the ground truth is exactly known in closed form -- see the module's own doc comment for why.

**Configuration**: 200 replicate profiles per cell, seed 20260904, N in [4, 6, 8], proportional/additive measurement noise SD 0.1/0.02.

## Results

Bias/RMSE of trapezoidal AUClast and observed Cmax against the closed-form truth, and terminal-slope (lambda_z) recovery among replicates where the reference terminal-selection rule actually selected a terminal phase (`lambda_z_valid`, which can be well below the replicate count at small N -- an honest, expected finding for a short sampling schedule, not a bug).

### Route: iv_bolus

**Weight preset: `auc_only`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | -4.6449 | 4.7629 | -2.8530 | 2.8607 | 0/200 | n/a | n/a |
| 4 | naive_even | -13.7412 | 13.7532 | -4.3208 | 4.3214 | 0/200 | n/a | n/a |
| 6 | optimized | -3.4661 | 3.5886 | -1.8690 | 1.8923 | 200/200 | -0.00247 | 0.05631 |
| 6 | naive_even | -9.7316 | 9.7649 | -3.5056 | 3.5087 | 199/200 | -0.00091 | 0.08109 |
| 8 | optimized | -2.5480 | 2.6958 | -1.3852 | 1.4303 | 200/200 | -0.00305 | 0.05032 |
| 8 | naive_even | -7.2842 | 7.3252 | -2.8410 | 2.8480 | 200/200 | 0.00022 | 0.06726 |

**Weight preset: `auc_cmax`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | -4.5453 | 4.6686 | -2.8599 | 2.8662 | 0/200 | n/a | n/a |
| 4 | naive_even | -13.7912 | 13.8035 | -4.3275 | 4.3280 | 0/200 | n/a | n/a |
| 6 | optimized | -3.4206 | 3.5261 | -1.8735 | 1.8999 | 200/200 | -0.01285 | 0.04993 |
| 6 | naive_even | -9.7222 | 9.7503 | -3.5049 | 3.5078 | 200/200 | -0.00487 | 0.07482 |
| 8 | optimized | -2.6748 | 2.7834 | -1.3741 | 1.4220 | 200/200 | -0.00561 | 0.05794 |
| 8 | naive_even | -7.4049 | 7.4507 | -2.8882 | 2.8966 | 198/200 | -0.00212 | 0.07011 |

**Weight preset: `auc_cmax_terminal`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | -4.5473 | 4.6780 | -2.8514 | 2.8592 | 0/200 | n/a | n/a |
| 4 | naive_even | -13.7688 | 13.7802 | -4.3242 | 4.3247 | 0/200 | n/a | n/a |
| 6 | optimized | -3.4276 | 3.5384 | -1.8773 | 1.9051 | 200/200 | -0.00965 | 0.04877 |
| 6 | naive_even | -9.6666 | 9.6979 | -3.4876 | 3.4908 | 199/200 | -0.01058 | 0.07805 |
| 8 | optimized | -2.6618 | 2.7914 | -1.4140 | 1.4635 | 200/200 | -0.00508 | 0.04900 |
| 8 | naive_even | -7.4257 | 7.4689 | -2.8870 | 2.8949 | 200/200 | -0.00409 | 0.08296 |

### Route: oral

**Weight preset: `auc_only`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | 0.0408 | 1.5981 | -1.7863 | 1.7913 | 0/200 | n/a | n/a |
| 4 | naive_even | -12.1114 | 12.1314 | -2.4505 | 2.4519 | 0/200 | n/a | n/a |
| 6 | optimized | 0.1081 | 1.3302 | -0.5601 | 0.6157 | 159/200 | -0.00324 | 0.05722 |
| 6 | naive_even | -7.1650 | 7.2337 | -1.4474 | 1.4602 | 200/200 | 0.00529 | 0.07680 |
| 8 | optimized | 0.2635 | 1.0348 | 0.0201 | 0.2909 | 200/200 | -0.00425 | 0.04982 |
| 8 | naive_even | -4.3577 | 4.4580 | -0.7200 | 0.7635 | 199/200 | 0.01871 | 0.10278 |

**Weight preset: `auc_cmax`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | 0.4389 | 1.4918 | -1.2067 | 1.2241 | 0/200 | n/a | n/a |
| 4 | naive_even | -12.1352 | 12.1605 | -2.4569 | 2.4587 | 0/200 | n/a | n/a |
| 6 | optimized | 0.1507 | 1.1994 | -0.2890 | 0.4219 | 165/200 | -0.01450 | 0.05816 |
| 6 | naive_even | -7.1669 | 7.2383 | -1.4364 | 1.4492 | 200/200 | 0.00869 | 0.09567 |
| 8 | optimized | 0.0897 | 1.0016 | 0.0001 | 0.2702 | 200/200 | -0.00441 | 0.05718 |
| 8 | naive_even | -4.4801 | 4.5857 | -0.7427 | 0.7893 | 199/200 | 0.00797 | 0.08564 |

**Weight preset: `auc_cmax_terminal`**

| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | optimized | 0.2129 | 1.4835 | -1.2225 | 1.2399 | 0/200 | n/a | n/a |
| 4 | naive_even | -12.0420 | 12.0626 | -2.4437 | 2.4452 | 0/200 | n/a | n/a |
| 6 | optimized | -0.0445 | 1.2916 | -0.3167 | 0.4584 | 149/200 | -0.01319 | 0.05434 |
| 6 | naive_even | -7.0578 | 7.1229 | -1.4223 | 1.4350 | 199/200 | -0.01445 | 0.06113 |
| 8 | optimized | 0.3487 | 1.0750 | 0.0624 | 0.2719 | 200/200 | -0.00728 | 0.05533 |
| 8 | naive_even | -4.4663 | 4.5623 | -0.7378 | 0.7764 | 200/200 | 0.01097 | 0.09352 |

## Scope and honesty notes

- This measures recovery of a *known* underlying curve under realistic per-point measurement noise; it does not measure robustness to population parameter uncertainty (IIV/IOV), which is deliberately disabled here (see the module doc comment).
- The Cmax-proximity and terminal-spread objective terms are documented smooth proxies (Gaussian-kernel soft-selection, sigmoid-gated weighted variance), not the only possible design-optimality formulation -- see `docs/guide/17_optimal_sampling_design.md`.
- Whether `weight_cmax`/`weight_terminal` measurably improve recovery over the AUC-only default depends on the route, N, and how much the AUC objective alone already happens to spread samples usefully; the table above reports this as measured, not assumed.

## Regenerating

```bash
cargo run -p opnca-ml --example run_sampling_design_calibration
```
