#!/usr/bin/env Rscript

# Independent implementation-equivalence comparator for opnca-ml's metabolite/unbound
# module: fixed, literal (non-random) inputs, computed independently in R (base
# arithmetic for the MPR case, numDeriv numerical differentiation for the two
# uncertainty-propagation cases), and written to a JSON fixture that
# crates/opnca-ml/tests/metabolite_comparator_equivalence.rs checks opnca's own
# output against. This is a code-equivalence check, distinct from the self-simulation
# calibration studies in validation/ml/metabolite/.
suppressPackageStartupMessages(library(numDeriv))

output <- if (length(commandArgs(trailingOnly = TRUE))) {
  commandArgs(trailingOnly = TRUE)[[1]]
} else {
  "validation/comparators/metabolite/metabolite_comparator.json"
}

## ---- (a) Metabolite-to-parent ratio (MPR), base R arithmetic ----
## MPR_AUC = (AUC_M / AUC_P) * (MW_P / MW_M); MPR_Cmax analogous.
## Matches crates/opnca-ml/src/metabolite/ratio.rs::compute_metabolite_ratios exactly.

parent_mw <- 300.0
metabolite_mw <- 316.0

pairs <- list(
  list(parent_auc = 100.0, metabolite_auc = 25.0, parent_cmax = 10.0, metabolite_cmax = 3.0),
  list(parent_auc = 150.0, metabolite_auc = 45.0, parent_cmax = 15.0, metabolite_cmax = 3.75),
  list(parent_auc = 80.0, metabolite_auc = 16.0, parent_cmax = 8.0, metabolite_cmax = 2.8)
)

mw_ratio <- parent_mw / metabolite_mw
mpr_auc <- sapply(pairs, function(p) (p$metabolite_auc / p$parent_auc) * mw_ratio)
mpr_cmax <- sapply(pairs, function(p) (p$metabolite_cmax / p$parent_cmax) * mw_ratio)

log_mpr_auc <- log(mpr_auc)
log_mpr_cmax <- log(mpr_cmax)
n <- length(pairs)

mean_log_auc <- mean(log_mpr_auc)
mean_log_cmax <- mean(log_mpr_cmax)
var_log_auc <- var(log_mpr_auc)
var_log_cmax <- var(log_mpr_cmax)
se_log_auc <- sqrt(var_log_auc / n)
se_log_cmax <- sqrt(var_log_cmax / n)

## compute_metabolite_ratios(pairs, alpha) reports a (1 - 2*alpha) CI via
## two_sided_t_critical_value(df, alpha * 2.0), which is qt(1 - alpha, df).
mpr_alpha <- 0.05
df_mpr <- n - 1
t_crit_mpr <- qt(1 - mpr_alpha, df_mpr)

gmr_auc <- exp(mean_log_auc)
gmr_auc_lower <- exp(mean_log_auc - t_crit_mpr * se_log_auc)
gmr_auc_upper <- exp(mean_log_auc + t_crit_mpr * se_log_auc)
gmr_cmax <- exp(mean_log_cmax)
gmr_cmax_lower <- exp(mean_log_cmax - t_crit_mpr * se_log_cmax)
gmr_cmax_upper <- exp(mean_log_cmax + t_crit_mpr * se_log_cmax)

mpr_result <- list(
  geometric_mean_mpr_auc = gmr_auc,
  mpr_auc_ci_lower = gmr_auc_lower,
  mpr_auc_ci_upper = gmr_auc_upper,
  geometric_mean_mpr_cmax = gmr_cmax,
  mpr_cmax_ci_lower = gmr_cmax_lower,
  mpr_cmax_ci_upper = gmr_cmax_upper
)

## ---- (b) Linear (constant) fu unbound exposure + delta-method SE via numDeriv ----
## AUC_u = AUC_total * fu is exact-linear; se(AUC_u) is checked both by the exact
## closed form and by numDeriv::grad on the same scalar function of fu, to
## independently confirm opnca's analytic Jacobian (d AUC_u / d fu = AUC_total).

total_auc <- 500.0
total_cmax <- 50.0
fu_value <- 0.08
fu_cv_percent <- 12.0
fu_n_replicates <- 4
linear_alpha <- 0.05

se_fu <- (fu_cv_percent / 100.0 * fu_value) / sqrt(fu_n_replicates)

auc_u_fn <- function(fu) total_auc * fu
cmax_u_fn <- function(fu) total_cmax * fu

grad_auc_u <- grad(auc_u_fn, fu_value)
grad_cmax_u <- grad(cmax_u_fn, fu_value)

se_auc_u <- abs(grad_auc_u) * se_fu
se_cmax_u <- abs(grad_cmax_u) * se_fu

df_fu <- fu_n_replicates - 1
t_crit_fu <- qt(1 - linear_alpha, df_fu)

unbound_auc <- auc_u_fn(fu_value)
unbound_cmax <- cmax_u_fn(fu_value)

linear_fu_result <- list(
  unbound_auc = unbound_auc,
  unbound_cmax = unbound_cmax,
  se_fu = se_fu,
  grad_auc_u_d_fu = grad_auc_u,
  grad_cmax_u_d_fu = grad_cmax_u,
  unbound_auc_ci_lower = unbound_auc - t_crit_fu * se_auc_u,
  unbound_auc_ci_upper = unbound_auc + t_crit_fu * se_auc_u,
  unbound_cmax_ci_lower = unbound_cmax - t_crit_fu * se_cmax_u,
  unbound_cmax_ci_upper = unbound_cmax + t_crit_fu * se_cmax_u
)

## ---- (c) Saturable (Langmuir Kd/Bmax) unbound exposure SE via numDeriv ----
## Cu solves C_total = Cu + Bmax*Cu/(Kd+Cu); AUC_u(Kd,Bmax) is the exact linear
## trapezoidal integral of Cu(t) over the fixed profile below. numDeriv::grad on
## this two-parameter function independently cross-checks opnca's analytic implicit-
## differentiation Jacobian (evaluate_saturable_unbound_sensitivity), and the
## resulting delta-method SE cross-checks propagate_saturable_unbound_uncertainty.

times <- c(0.0, 1.0, 2.0, 4.0, 8.0, 12.0)
concs <- c(0.0, 60.0, 45.0, 25.0, 10.0, 3.0)
kd0 <- 8.0
bmax0 <- 40.0
kd_cv_percent <- 10.0
bmax_cv_percent <- 15.0
sat_alpha <- 0.05

solve_cu <- function(total_c, kd, bmax) {
  if (total_c <= 0) {
    return(0.0)
  }
  b <- kd + bmax - total_c
  disc <- b * b + 4 * kd * total_c
  cu <- (-b + sqrt(disc)) / 2
  min(max(cu, 0.0), total_c)
}

auc_u_saturable_fn <- function(par) {
  kd <- par[1]
  bmax <- par[2]
  cu <- sapply(concs, function(c_tot) solve_cu(c_tot, kd, bmax))
  n_t <- length(times)
  auc <- 0.0
  for (i in 2:n_t) {
    dt <- times[i] - times[i - 1]
    if (dt > 0) {
      auc <- auc + 0.5 * dt * (cu[i - 1] + cu[i])
    }
  }
  auc
}

auc_u_point <- auc_u_saturable_fn(c(kd0, bmax0))
grad_sat <- grad(auc_u_saturable_fn, c(kd0, bmax0))
grad_kd <- grad_sat[1]
grad_bmax <- grad_sat[2]

var_kd <- (kd_cv_percent / 100.0 * kd0)^2
var_bmax <- (bmax_cv_percent / 100.0 * bmax0)^2
var_auc_u <- grad_kd^2 * var_kd + grad_bmax^2 * var_bmax
se_auc_u_sat <- sqrt(var_auc_u)

## propagate_saturable_unbound_uncertainty uses df = 100_000 as a large-df
## Student-t approximation to the normal quantile.
t_crit_sat <- qt(1 - sat_alpha, 100000)

saturable_result <- list(
  unbound_auc_point_estimate = auc_u_point,
  d_auc_u_d_kd = grad_kd,
  d_auc_u_d_bmax = grad_bmax,
  se_auc_u = se_auc_u_sat,
  auc_unbound_ci_lower = auc_u_point - t_crit_sat * se_auc_u_sat,
  auc_unbound_ci_upper = auc_u_point + t_crit_sat * se_auc_u_sat
)

## ---- write fixture ----

fixture <- list(
  schema_version = 1,
  description = paste(
    "Independent implementation-equivalence comparator for opnca-ml::metabolite:",
    "(a) MPR via base R arithmetic on fixed literal parent/metabolite pairs;",
    "(b) linear-fu unbound exposure + delta-method SE via numDeriv::grad;",
    "(c) saturable Langmuir Kd/Bmax unbound exposure SE via numDeriv::grad."
  ),
  comparator = list(
    mpr = list(
      package = "base R arithmetic",
      version = paste(R.version$major, R.version$minor, sep = "."),
      generated_by = "generate_metabolite_comparator.R",
      role = "scientific correctness comparator, never a speed baseline"
    ),
    linear_fu = list(
      package = "numDeriv",
      version = as.character(packageVersion("numDeriv")),
      generated_by = "generate_metabolite_comparator.R",
      role = "scientific correctness comparator, never a speed baseline"
    ),
    saturable = list(
      package = "numDeriv",
      version = as.character(packageVersion("numDeriv")),
      generated_by = "generate_metabolite_comparator.R",
      role = "scientific correctness comparator, never a speed baseline"
    )
  ),
  mpr_case = list(
    parent_mw = parent_mw,
    metabolite_mw = metabolite_mw,
    alpha = mpr_alpha,
    pairs = pairs,
    expected = mpr_result
  ),
  linear_fu_case = list(
    total_auc = total_auc,
    total_cmax = total_cmax,
    fu_value = fu_value,
    fu_cv_percent = fu_cv_percent,
    fu_n_replicates = fu_n_replicates,
    alpha = linear_alpha,
    expected = linear_fu_result
  ),
  saturable_case = list(
    times = times,
    total_concentrations = concs,
    kd = kd0,
    bmax = bmax0,
    kd_cv_percent = kd_cv_percent,
    bmax_cv_percent = bmax_cv_percent,
    alpha = sat_alpha,
    expected = saturable_result
  )
)

jsonlite::write_json(
  fixture,
  output,
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = 16,
  null = "null"
)

cat("Wrote", output, "\n")
