//! Independent profile-wise controls for censored likelihood evaluation.
//!
//! The normal log-CDF scalar is shared as an allowed low-level numerical primitive;
//! mask handling, model construction, accumulation, and diagnostics are independently
//! implemented here rather than calling `opnca-likelihood`'s batch evaluators.

use opnca_likelihood::{normal_log_cdf, LocalModelParameters, OccasionModelParameters};
use opnca_types::BatchInput;

const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCensoredLikelihood {
    pub log_likelihood: f64,
    pub observed_count: usize,
    pub blq_count: usize,
    pub structurally_identifiable: bool,
    pub finite: bool,
}

fn observed(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.observed[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.blq[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

fn censored(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.blq[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

fn scalar_contribution(
    batch: &BatchInput,
    profile: usize,
    time: usize,
    mean: f64,
    sigma: f64,
) -> Result<Option<(f64, bool)>, String> {
    let is_observed = observed(batch, profile, time);
    let is_censored = censored(batch, profile, time);
    if !is_observed && !is_censored {
        return Ok(None);
    }
    if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(format!(
            "invalid model parameter at profile {profile}, time {time}"
        ));
    }
    if is_observed {
        let concentration = batch.concentration[[profile, time]];
        if !concentration.is_finite() || concentration <= 0.0 {
            return Err(format!(
                "invalid observed concentration at profile {profile}, time {time}"
            ));
        }
        let residual = (concentration.ln() - mean) / sigma;
        Ok(Some((
            -sigma.ln() - residual * residual / 2.0 - LOG_SQRT_2_PI,
            true,
        )))
    } else if is_censored {
        let lloq = batch
            .lloq
            .as_ref()
            .ok_or_else(|| "active BLQ cell has no LLOQ tensor".to_owned())?[[profile, time]];
        if !lloq.is_finite() || lloq <= 0.0 {
            return Err(format!("invalid LLOQ at profile {profile}, time {time}"));
        }
        Ok(Some((normal_log_cdf((lloq.ln() - mean) / sigma), false)))
    } else {
        unreachable!("active contribution state checked above")
    }
}

pub fn local_log_likelihood_reference(
    batch: &BatchInput,
    parameters: &LocalModelParameters,
) -> Result<Vec<ReferenceCensoredLikelihood>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if parameters.intercept.dim() != (n_profiles, 1)
        || parameters.slope.dim() != (n_profiles, 1)
        || parameters.sigma.dim() != (n_profiles, 1)
    {
        return Err("local parameter shape mismatch".into());
    }
    let mut output = Vec::with_capacity(n_profiles);
    for profile in 0..n_profiles {
        let mut log_likelihood = 0.0;
        let mut observed_count = 0;
        let mut blq_count = 0;
        let mut first_time: Option<f64> = None;
        let mut last_time: Option<f64> = None;
        for time in 0..n_time {
            let mean = parameters.intercept[[profile, 0]]
                + parameters.slope[[profile, 0]] * batch.actual_time[[profile, time]];
            if let Some((value, is_observed)) =
                scalar_contribution(batch, profile, time, mean, parameters.sigma[[profile, 0]])?
            {
                log_likelihood += value;
                if is_observed {
                    observed_count += 1;
                    first_time.get_or_insert(batch.actual_time[[profile, time]]);
                    last_time = Some(batch.actual_time[[profile, time]]);
                } else {
                    blq_count += 1;
                }
            }
        }
        let structurally_identifiable = observed_count >= 3
            && matches!((first_time, last_time), (Some(first), Some(last)) if last > first);
        output.push(ReferenceCensoredLikelihood {
            log_likelihood,
            observed_count,
            blq_count,
            structurally_identifiable,
            finite: log_likelihood.is_finite(),
        });
    }
    Ok(output)
}

pub fn occasion_log_likelihood_reference(
    batch: &BatchInput,
    parameters: &OccasionModelParameters,
) -> Result<Vec<ReferenceCensoredLikelihood>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if parameters.mean.dim() != (1, n_time) || parameters.sigma.dim() != (1, n_time) {
        return Err("occasion parameter shape mismatch".into());
    }
    let nominal = batch
        .nominal_time
        .as_ref()
        .ok_or_else(|| "occasion likelihood requires nominal time".to_owned())?;
    let mut output = Vec::with_capacity(n_time);
    for time in 0..n_time {
        let mut log_likelihood = 0.0;
        let mut observed_count = 0;
        let mut blq_count = 0;
        let mut label: Option<f64> = None;
        for profile in 0..n_profiles {
            if !observed(batch, profile, time) && !censored(batch, profile, time) {
                continue;
            }
            let current = nominal[[profile, time]];
            if !current.is_finite() || label.map(|expected| expected != current).unwrap_or(false) {
                return Err(format!("misaligned nominal occasion at column {time}"));
            }
            label = Some(current);
            if let Some((value, is_observed)) = scalar_contribution(
                batch,
                profile,
                time,
                parameters.mean[[0, time]],
                parameters.sigma[[0, time]],
            )? {
                log_likelihood += value;
                if is_observed {
                    observed_count += 1;
                } else {
                    blq_count += 1;
                }
            }
        }
        output.push(ReferenceCensoredLikelihood {
            log_likelihood,
            observed_count,
            blq_count,
            structurally_identifiable: observed_count >= 2,
            finite: log_likelihood.is_finite(),
        });
    }
    Ok(output)
}
