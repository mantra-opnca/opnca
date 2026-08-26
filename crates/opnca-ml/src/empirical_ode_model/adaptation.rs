//! Batched test-time latent adaptation for empirical neural ODEs.
//!
//! Under a frozen learned ODE prior, test-time adaptation optimizes the low-dimensional
//! latent vector `w` for each profile in a batch to minimize observation reconstruction error.
//! Because the ODE derivative field is frozen, the resulting continuous curve is strictly
//! constrained to valid pharmacokinetic dynamics without overfitting noise or requiring
//! structural parameter estimation.

use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::ElementConversion;
use serde::{Deserialize, Serialize};

use super::{EmpiricalNeuralOde, EmpiricalOdeInput};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatentAdaptationConfig {
    /// Number of gradient steps for test-time latent adaptation. Default 20.
    #[serde(default = "default_adaptation_steps")]
    pub steps: usize,
    /// Learning rate for latent optimization. Default 0.05.
    #[serde(default = "default_adaptation_learning_rate")]
    pub learning_rate: f64,
    /// L2 regularization weight penalizing deviation from encoder prior w0. Default 0.01.
    #[serde(default = "default_prior_regularization_weight")]
    pub prior_regularization_weight: f64,
    /// Early stopping loss delta tolerance. Default 1e-4.
    #[serde(default = "default_early_stopping_tolerance")]
    pub early_stopping_tolerance: f64,
    /// Huber loss delta for robust log-residual penalty. Default 0.5.
    #[serde(default = "default_huber_delta")]
    pub huber_delta: f32,
    /// Whether test-time adaptation is enabled. Default true.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

const fn default_adaptation_steps() -> usize {
    50
}

const fn default_adaptation_learning_rate() -> f64 {
    0.08
}

const fn default_prior_regularization_weight() -> f64 {
    0.0001
}

const fn default_early_stopping_tolerance() -> f64 {
    1e-6
}

const fn default_huber_delta() -> f32 {
    0.5
}

const fn default_enabled() -> bool {
    true
}

impl Default for LatentAdaptationConfig {
    fn default() -> Self {
        Self {
            steps: default_adaptation_steps(),
            learning_rate: default_adaptation_learning_rate(),
            prior_regularization_weight: default_prior_regularization_weight(),
            early_stopping_tolerance: default_early_stopping_tolerance(),
            huber_delta: default_huber_delta(),
            enabled: default_enabled(),
        }
    }
}

impl LatentAdaptationConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.prior_regularization_weight.is_finite()
            || self.prior_regularization_weight < 0.0
            || !self.early_stopping_tolerance.is_finite()
            || self.early_stopping_tolerance < 0.0
            || !self.huber_delta.is_finite()
            || self.huber_delta <= 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid latent adaptation configuration parameters".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptationTelemetry {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps_taken: usize,
    pub loss_reduction_pct: f32,
}

/// Adapt latent vectors for a batch of profiles to match observed quantifiable points.
pub fn adapt_latents_batched<B: AutodiffBackend>(
    model: &EmpiricalNeuralOde<B>,
    pooled: Tensor<B, 2>,
    initial_latent: Tensor<B, 2>,
    input: &EmpiricalOdeInput<B>,
    observed_log: Tensor<B, 2>,
    observed_weight: Tensor<B, 2>,
    config: &LatentAdaptationConfig,
) -> Result<(Tensor<B, 2>, AdaptationTelemetry), MlError> {
    config.validate()?;
    if !config.enabled || config.steps == 0 {
        return Ok((
            initial_latent,
            AdaptationTelemetry {
                initial_loss: 0.0,
                final_loss: 0.0,
                steps_taken: 0,
                loss_reduction_pct: 0.0,
            },
        ));
    }

    let raw_inner = initial_latent.inner();
    let prior_latent = Tensor::<B, 2>::from_inner(raw_inner.clone());
    let mut current_latent = Tensor::<B, 2>::from_inner(raw_inner).require_grad();
    let mut initial_loss_val: Option<f32> = None;
    let mut prev_loss_val = f32::INFINITY;
    let mut final_loss_val = 0.0f32;
    let mut steps_taken = 0;

    // Adam optimizer moments
    let mut m = Tensor::<B, 2>::zeros_like(&current_latent);
    let mut v = Tensor::<B, 2>::zeros_like(&current_latent);
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let lr = config.learning_rate as f32;

    for step in 0..config.steps {
        let output = model.solve_from_latent(pooled.clone(), current_latent.clone(), input);
        let predicted_log = output.clean_concentration.clamp_min(1e-12).log();
        let residual = predicted_log.clone() - observed_log.clone();

        // NLME Residual Unexplained Variance (RUV) log-likelihood
        // With robust pseudo-Huber likelihood (sigma_ruv = 0.15)
        let sigma_ruv = 0.15f32;
        let scaled_diff_sq = (residual / sigma_ruv).powf_scalar(2.0);
        let robust_ruv = ((Tensor::ones_like(&scaled_diff_sq) + scaled_diff_sq.clone()).sqrt()
            - Tensor::ones_like(&scaled_diff_sq))
            * 2.0;
        let obs_loss = (robust_ruv * observed_weight.clone()).sum_dim(1).mean();

        // Soft peak tracking: Cmax and Tmax
        let pred_peak_weight =
            burn::tensor::activation::softmax(predicted_log.clone().mul_scalar(10.0), 1);
        let pred_tmax = (pred_peak_weight.clone() * input.actual_time.clone()).sum_dim(1);
        let obs_peak_weight =
            burn::tensor::activation::softmax(observed_log.clone().mul_scalar(10.0), 1);
        let obs_tmax = (obs_peak_weight.clone() * input.actual_time.clone()).sum_dim(1);

        let pred_cmax_log = (pred_peak_weight * predicted_log).sum_dim(1);
        let obs_cmax_log = (obs_peak_weight * observed_log.clone()).sum_dim(1);

        let peak_loss = ((pred_cmax_log - obs_cmax_log).powf_scalar(2.0) * 4.0
            + (pred_tmax - obs_tmax).powf_scalar(2.0) * 2.0)
            .mean();

        // NLME Inter-Individual Variability (IIV / Omega) Shrinkage Penalty: eta^T Omega^-1 eta
        let lat_dim = current_latent.dims()[1];
        let mut omega_diag = vec![0.5f32, 0.5, 0.5, 0.5, 0.25, 0.25, 0.5, 0.5];
        if lat_dim > omega_diag.len() {
            omega_diag.resize(lat_dim, 1.0);
        } else if lat_dim < omega_diag.len() {
            omega_diag.truncate(lat_dim);
        }
        let omega_tensor = Tensor::from_data(
            burn::tensor::TensorData::new(omega_diag, [1, lat_dim]),
            &current_latent.device(),
        );
        let eta_sq = (current_latent.clone() - prior_latent.clone()).powf_scalar(2.0);
        let prior_loss = (eta_sq / omega_tensor).sum_dim(1).mean()
            * (config.prior_regularization_weight as f32 * 10.0).max(0.01);

        let total_loss = obs_loss + peak_loss + prior_loss;
        let loss_scalar: f32 = total_loss.clone().into_scalar().elem();

        if !loss_scalar.is_finite() {
            break;
        }

        if initial_loss_val.is_none() {
            initial_loss_val = Some(loss_scalar);
        }
        final_loss_val = loss_scalar;
        steps_taken = step + 1;

        if (prev_loss_val - loss_scalar).abs() < config.early_stopping_tolerance as f32 && step > 10
        {
            break;
        }
        prev_loss_val = loss_scalar;

        let grads = total_loss.backward();
        if let Some(grad) = current_latent.grad(&grads) {
            let t = (step + 1) as i32;
            let grad_val = Tensor::<B, 2>::from_inner(grad);
            m = m * beta1 + grad_val.clone() * (1.0 - beta1);
            v = v * beta2 + grad_val.powf_scalar(2.0) * (1.0 - beta2);
            let m_hat = m.clone() / (1.0 - beta1.powi(t));
            let v_hat = v.clone() / (1.0 - beta2.powi(t));
            let step_update = m_hat / (v_hat.sqrt() + eps) * lr;
            let updated = current_latent.inner() - step_update.inner();
            current_latent = Tensor::from_inner(updated).require_grad();
        } else {
            break;
        }
    }

    let initial_loss = initial_loss_val.unwrap_or(final_loss_val);
    let loss_reduction_pct = if initial_loss > 1e-6 {
        ((initial_loss - final_loss_val) / initial_loss * 100.0).max(0.0)
    } else {
        0.0
    };

    Ok((
        current_latent,
        AdaptationTelemetry {
            initial_loss,
            final_loss: final_loss_val,
            steps_taken,
            loss_reduction_pct,
        },
    ))
}
