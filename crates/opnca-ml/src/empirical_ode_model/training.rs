//! Synthetic training for the empirical one-state neural ODE.

use std::collections::{BTreeMap, BTreeSet};

use burn::backend::{Autodiff, Flex};
use burn::module::AutodiffModule;
use burn::optim::{grad_clipping::GradientClippingConfig, AdamConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::TensorData;
use serde::{Deserialize, Serialize};

use super::{
    checkpoint_bytes, prepare_empirical_input, EmpiricalNeuralOde, EmpiricalOdeConfig,
    EmpiricalOdeReconstructor,
};
use crate::burn_model::{initialize_flex_f32, prepare_host_batch_for_model, sha256};
use crate::clean_curve::reconstruct_clean_curves;
use crate::data::{CorpusPartition, SyntheticCorpus};
use crate::endpoints::EndpointConditioningBatch;
use crate::evaluation::{
    evaluate_synthetic_robustness, RobustnessGateConfig, SyntheticRobustnessReport,
};
use crate::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use crate::{CleanCurveConfig, MlError};

pub type TrainingBackend = Autodiff<Flex>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmpiricalOdeTrainingConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub posterior_draws: usize,
    pub clean_curve_weight: f64,
    pub observed_anchor_weight: f64,
    /// Extra pointwise clean-target weight near the dose and early absorption phase.
    #[serde(default = "default_early_phase_weight")]
    pub early_phase_weight: f64,
    /// Extra pointwise clean-target weight where truth is close to its profile peak.
    #[serde(default = "default_peak_region_weight")]
    pub peak_region_weight: f64,
    /// Direct log-Cmax supervision on synthetic clean truth.
    #[serde(default = "default_peak_value_weight")]
    pub peak_value_weight: f64,
    /// Direct normalized soft-Tmax supervision on synthetic clean truth.
    #[serde(default = "default_peak_time_weight")]
    pub peak_time_weight: f64,
    pub state_curvature_weight: f64,
    pub kl_weight: f64,
    pub gradient_clip_norm: Option<f32>,
    #[serde(default = "default_maximum_stratum_log_rmse")]
    pub maximum_stratum_log_rmse: f64,
    #[serde(default = "default_maximum_cmax_relative_error")]
    pub maximum_cmax_relative_error: f64,
    #[serde(default = "default_maximum_tmax_fraction_error")]
    pub maximum_tmax_fraction_error: f64,
    #[serde(default = "default_maximum_peak_width_fraction_error")]
    pub maximum_peak_width_fraction_error: f64,
    #[serde(default = "default_maximum_direction_disagreement")]
    pub maximum_direction_disagreement: f64,
    /// Number of inner adaptation steps during meta-training (MAML). Default 0.
    #[serde(default)]
    pub meta_adaptation_steps: usize,
    /// Inner loop learning rate for meta-training. Default 0.05.
    #[serde(default = "default_meta_adaptation_lr")]
    pub meta_adaptation_learning_rate: f64,
    pub seed: u64,
}

const fn default_meta_adaptation_lr() -> f64 {
    0.05
}

const fn default_early_phase_weight() -> f64 {
    2.0
}

const fn default_peak_region_weight() -> f64 {
    4.0
}

const fn default_peak_value_weight() -> f64 {
    2.0
}

const fn default_peak_time_weight() -> f64 {
    1.0
}

const fn default_maximum_stratum_log_rmse() -> f64 {
    1.0
}

const fn default_maximum_cmax_relative_error() -> f64 {
    0.25
}

const fn default_maximum_tmax_fraction_error() -> f64 {
    0.15
}

const fn default_maximum_peak_width_fraction_error() -> f64 {
    0.20
}

const fn default_maximum_direction_disagreement() -> f64 {
    0.15
}

impl Default for EmpiricalOdeTrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 200,
            learning_rate: 5e-4,
            posterior_draws: 4,
            clean_curve_weight: 4.0,
            observed_anchor_weight: 0.05,
            early_phase_weight: default_early_phase_weight(),
            peak_region_weight: default_peak_region_weight(),
            peak_value_weight: default_peak_value_weight(),
            peak_time_weight: default_peak_time_weight(),
            state_curvature_weight: 0.0,
            kl_weight: 1e-3,
            gradient_clip_norm: Some(5.0),
            maximum_stratum_log_rmse: default_maximum_stratum_log_rmse(),
            maximum_cmax_relative_error: default_maximum_cmax_relative_error(),
            maximum_tmax_fraction_error: default_maximum_tmax_fraction_error(),
            maximum_peak_width_fraction_error: default_maximum_peak_width_fraction_error(),
            maximum_direction_disagreement: default_maximum_direction_disagreement(),
            meta_adaptation_steps: 0,
            meta_adaptation_learning_rate: default_meta_adaptation_lr(),
            seed: 20_260_825,
        }
    }
}

impl EmpiricalOdeTrainingConfig {
    fn validate(&self) -> Result<(), MlError> {
        if self.epochs == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.posterior_draws < 2
            || !self.meta_adaptation_learning_rate.is_finite()
            || self.meta_adaptation_learning_rate <= 0.0
            || [
                self.clean_curve_weight,
                self.observed_anchor_weight,
                self.early_phase_weight,
                self.peak_region_weight,
                self.peak_value_weight,
                self.peak_time_weight,
                self.state_curvature_weight,
                self.kl_weight,
            ]
            .into_iter()
            .any(|value| !value.is_finite() || value < 0.0)
            || self
                .gradient_clip_norm
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            || [
                self.maximum_stratum_log_rmse,
                self.maximum_cmax_relative_error,
                self.maximum_tmax_fraction_error,
                self.maximum_peak_width_fraction_error,
                self.maximum_direction_disagreement,
            ]
            .into_iter()
            .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(MlError::InvalidRequest(
                "invalid empirical neural-ODE training configuration".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmpiricalOdeCorpusStratum {
    pub stratum: String,
    pub profiles: usize,
    pub log_rmse: f64,
    pub median_cmax_relative_error: f64,
    pub median_tmax_fraction_error: f64,
    pub median_peak_width_fraction_error: f64,
    pub segment_direction_disagreement: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmpiricalOdeTrainingReport {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub best_epoch: usize,
    pub epochs: usize,
    pub training_profiles: usize,
    pub training_manifest_sha256: String,
    pub state_dimension: usize,
    pub structural_pk_parameters: Vec<String>,
    pub route_conditioning: bool,
    pub within_support_only: bool,
    pub robustness_gates: SyntheticRobustnessReport,
    pub corpus_strata: Vec<EmpiricalOdeCorpusStratum>,
    pub missing_required_strata: Vec<String>,
    pub all_corpus_shape_gates_passed: bool,
}

pub fn train_empirical_ode_synthetic(
    corpus: &SyntheticCorpus,
    model_config: &EmpiricalOdeConfig,
    training_config: &EmpiricalOdeTrainingConfig,
) -> Result<(EmpiricalOdeReconstructor, EmpiricalOdeTrainingReport), MlError> {
    model_config.validate()?;
    training_config.validate()?;
    let training_profiles = corpus
        .profiles
        .iter()
        .filter(|profile| profile.partition == CorpusPartition::Train)
        .count();
    if training_profiles == 0 || training_profiles == corpus.profiles.len() {
        return Err(MlError::Dataset(
            "empirical neural-ODE corpus requires training and held-out profiles".into(),
        ));
    }
    let device = Device::<TrainingBackend>::default();
    initialize_flex_f32(&device)?;
    TrainingBackend::seed(&device, training_config.seed);
    let mut model = EmpiricalNeuralOde::<TrainingBackend>::new(model_config, &device)?;
    let mut optimizer = AdamConfig::new()
        .with_grad_clipping(
            training_config
                .gradient_clip_norm
                .map(GradientClippingConfig::Norm),
        )
        .init();
    let endpoints = EndpointConditioningBatch::from_synthetic_observed(
        &corpus.observed,
        (1.645 * corpus.config.residual_log_sd).max(0.15),
        0.90,
    )?;
    let grid = QueryGridPolicy::InputGrid;
    let request = ReconstructionRequest::from_batch(
        &corpus.observed,
        &grid,
        training_config.posterior_draws,
        training_config.posterior_draws,
        training_config.seed,
    )
    .with_endpoint_conditioning(&endpoints);
    let host = prepare_host_batch_for_model(
        &request,
        0..training_config.posterior_draws,
        model_config.latent_size,
        true,
        false,
    )?;
    let targets = Targets::<TrainingBackend>::new(corpus, training_config.posterior_draws, &device);
    let mut initial_loss = None;
    let mut best_loss = f32::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_model = None;
    for epoch in 0..training_config.epochs {
        let input = prepare_empirical_input::<TrainingBackend>(&request, &host, &device)?;
        let output = if training_config.meta_adaptation_steps > 0 {
            let (pooled, latent_mean, latent_log_sd) = model.encode(&input);
            let sampled_latent = latent_mean.clone()
                + latent_log_sd.clone().exp() * input.encoded.latent_epsilon.clone();
            let adapt_config = super::adaptation::LatentAdaptationConfig {
                steps: training_config.meta_adaptation_steps,
                learning_rate: training_config.meta_adaptation_learning_rate,
                prior_regularization_weight: 0.01,
                early_stopping_tolerance: 1e-4,
                huber_delta: 0.5,
                enabled: true,
            };
            let (adapted_latent, _) = super::adaptation::adapt_latents_batched(
                &model,
                pooled.clone(),
                sampled_latent,
                &input,
                targets.observed_log.clone(),
                targets.observed_weight.clone() * targets.train_weight.clone(),
                &adapt_config,
            )?;
            let mut out = model.solve_from_latent(pooled, adapted_latent, &input);
            out.latent_mean = latent_mean;
            out.latent_log_sd = latent_log_sd;
            out
        } else {
            model.forward(input)
        };
        let loss = training_loss(&output, &targets, training_config);
        let scalar = loss.clone().into_scalar();
        if !scalar.is_finite() {
            return Err(MlError::Reconstruction(format!(
                "empirical neural-ODE training produced non-finite loss at epoch {epoch}"
            )));
        }
        initial_loss.get_or_insert(scalar);
        if scalar < best_loss {
            best_loss = scalar;
            best_epoch = epoch;
            best_model = Some(model.clone());
        }
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(training_config.learning_rate, model, gradients);
    }
    let model = best_model
        .ok_or_else(|| MlError::Reconstruction("training produced no checkpoint".into()))?
        .valid();
    let checkpoint = checkpoint_bytes(&model)?;
    let manifest = serde_json::to_vec(&(
        model_config,
        training_config,
        &corpus.config,
        &corpus.profiles,
        &corpus.observed,
        &corpus.truth,
        &endpoints,
    ))
    .map_err(|error| MlError::Artifact(error.to_string()))?;
    let manifest_sha256 = sha256(&manifest);
    let reconstructor = EmpiricalOdeReconstructor::from_trained_parts(
        model,
        model_config.clone(),
        sha256(&checkpoint),
        manifest_sha256.clone(),
    );
    let robustness_gates = evaluate_synthetic_robustness(
        &reconstructor,
        corpus,
        Some(&endpoints),
        &RobustnessGateConfig {
            clean_curve: CleanCurveConfig {
                draws: training_config.posterior_draws,
                draw_tile_size: training_config.posterior_draws,
                seed: training_config.seed,
                interval_probability: 0.90,
            },
            ..RobustnessGateConfig::default()
        },
    )?;
    let (corpus_strata, missing_required_strata) =
        corpus_shape_gates(&reconstructor, corpus, Some(&endpoints), training_config)?;
    let all_corpus_shape_gates_passed =
        missing_required_strata.is_empty() && corpus_strata.iter().all(|stratum| stratum.passed);
    Ok((
        reconstructor,
        EmpiricalOdeTrainingReport {
            initial_loss: initial_loss.unwrap_or(best_loss),
            final_loss: best_loss,
            best_epoch,
            epochs: training_config.epochs,
            training_profiles,
            training_manifest_sha256: manifest_sha256,
            state_dimension: model_config.state_dimension,
            structural_pk_parameters: Vec::new(),
            route_conditioning: true,
            within_support_only: true,
            robustness_gates,
            corpus_strata,
            missing_required_strata,
            all_corpus_shape_gates_passed,
        },
    ))
}

#[derive(Default)]
struct StratumAccumulator {
    profiles: BTreeSet<usize>,
    squared_log_errors: Vec<f64>,
    cmax_errors: Vec<f64>,
    tmax_errors: Vec<f64>,
    peak_width_errors: Vec<f64>,
    direction_disagreements: usize,
    direction_comparisons: usize,
}

fn corpus_shape_gates(
    reconstructor: &EmpiricalOdeReconstructor,
    corpus: &SyntheticCorpus,
    endpoints: Option<&EndpointConditioningBatch>,
    training: &EmpiricalOdeTrainingConfig,
) -> Result<(Vec<EmpiricalOdeCorpusStratum>, Vec<String>), MlError> {
    let grid = QueryGridPolicy::InputGrid;
    let mut request =
        ReconstructionRequest::from_batch(&corpus.observed, &grid, 4, 4, training.seed);
    if let Some(endpoints) = endpoints {
        request = request.with_endpoint_conditioning(endpoints);
    }
    let output = reconstruct_clean_curves(
        reconstructor,
        &request,
        &CleanCurveConfig {
            draws: 4,
            draw_tile_size: 4,
            seed: training.seed,
            interval_probability: 0.90,
        },
    )?;
    let mut strata: BTreeMap<String, StratumAccumulator> = BTreeMap::new();
    for (profile, curve) in output.curves.iter().enumerate() {
        let truth_meta = &corpus.profiles[profile];
        if truth_meta.partition == CorpusPartition::Train {
            continue;
        }
        let route = corpus.observed.metadata.route[profile];
        let mut labels = vec![
            "all_heldout".to_owned(),
            format!("route::{route:?}"),
            format!("absorption::{:?}", truth_meta.absorption_model),
            format!("elimination::{:?}", truth_meta.elimination_model),
            format!("disposition::{:?}", truth_meta.disposition_model),
            format!("partition::{:?}", truth_meta.partition),
            format!(
                "joint::route::{route:?}::disposition::{:?}::elimination::{:?}",
                truth_meta.disposition_model, truth_meta.elimination_model
            ),
        ];
        if route == opnca_types::Route::Extravascular {
            labels.push(format!(
                "joint::oral::absorption::{:?}::disposition::{:?}::elimination::{:?}",
                truth_meta.absorption_model,
                truth_meta.disposition_model,
                truth_meta.elimination_model
            ));
        }
        let predicted = curve
            .points
            .iter()
            .map(|point| point.clean_median.max(1e-12))
            .collect::<Vec<_>>();
        let truth = curve
            .points
            .iter()
            .map(|point| {
                corpus.truth.concentration[[
                    profile,
                    point
                        .input_index
                        .expect("input-grid reconstruction retains source indices"),
                ]]
                .max(1e-12)
            })
            .collect::<Vec<_>>();
        let times = curve
            .points
            .iter()
            .map(|point| point.actual_time)
            .collect::<Vec<_>>();
        let predicted_peak = maximum_index(&predicted);
        let truth_peak = maximum_index(&truth);
        let span = (times.last().copied().unwrap_or(1.0) - times.first().copied().unwrap_or(0.0))
            .max(f64::EPSILON);
        let cmax_error = (predicted[predicted_peak] / truth[truth_peak] - 1.0).abs();
        let tmax_error = (times[predicted_peak] - times[truth_peak]).abs() / span;
        let predicted_width = half_height_width(&predicted, &times, predicted_peak);
        let truth_width = half_height_width(&truth, &times, truth_peak);
        let width_error = (predicted_width - truth_width).abs() / span;
        for label in labels {
            let accumulator = strata.entry(label).or_default();
            accumulator.profiles.insert(profile);
            accumulator.cmax_errors.push(cmax_error);
            accumulator.tmax_errors.push(tmax_error);
            accumulator.peak_width_errors.push(width_error);
            accumulator.squared_log_errors.extend(
                predicted
                    .iter()
                    .zip(&truth)
                    .map(|(prediction, truth)| (prediction.ln() - truth.ln()).powi(2)),
            );
            for index in 1..truth.len() {
                let truth_change = truth[index] - truth[index - 1];
                if truth_change.abs() < 0.02 * truth[truth_peak] {
                    continue;
                }
                accumulator.direction_comparisons += 1;
                let predicted_change = predicted[index] - predicted[index - 1];
                if predicted_change * truth_change <= 0.0 {
                    accumulator.direction_disagreements += 1;
                }
            }
        }
    }
    let required = [
        "route::IntravenousBolus",
        "route::IntravenousInfusion",
        "route::Extravascular",
        "absorption::FirstOrder",
        "absorption::LaggedFirstOrder",
        "absorption::ParallelFirstOrder",
        "absorption::Transit",
        "absorption::MichaelisMenten",
        "absorption::DoublePeak",
        "elimination::Linear",
        "elimination::MichaelisMenten",
        "disposition::OneCompartment",
        "disposition::TwoCompartment",
        "disposition::ThreeCompartment",
        "disposition::TriExponential",
        "partition::Validation",
        "partition::CompoundHoldout",
        "partition::ParameterOod",
        "partition::ScheduleOod",
        "partition::StructuralOod",
    ];
    let missing = required
        .into_iter()
        .filter(|stratum| !strata.contains_key(*stratum))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let reports = strata
        .into_iter()
        .map(|(stratum, mut accumulator)| {
            let log_rmse = (accumulator.squared_log_errors.iter().sum::<f64>()
                / accumulator.squared_log_errors.len().max(1) as f64)
                .sqrt();
            let cmax = median_or_infinity(&mut accumulator.cmax_errors);
            let tmax = median_or_infinity(&mut accumulator.tmax_errors);
            let width = median_or_infinity(&mut accumulator.peak_width_errors);
            let direction = accumulator.direction_disagreements as f64
                / accumulator.direction_comparisons.max(1) as f64;
            EmpiricalOdeCorpusStratum {
                stratum,
                profiles: accumulator.profiles.len(),
                log_rmse,
                median_cmax_relative_error: cmax,
                median_tmax_fraction_error: tmax,
                median_peak_width_fraction_error: width,
                segment_direction_disagreement: direction,
                passed: log_rmse <= training.maximum_stratum_log_rmse
                    && cmax <= training.maximum_cmax_relative_error
                    && tmax <= training.maximum_tmax_fraction_error
                    && width <= training.maximum_peak_width_fraction_error
                    && direction <= training.maximum_direction_disagreement,
            }
        })
        .collect();
    Ok((reports, missing))
}

fn maximum_index(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(index, _)| index)
}

fn half_height_width(values: &[f64], times: &[f64], peak: usize) -> f64 {
    let threshold = values[peak] * 0.5;
    let first = values
        .iter()
        .position(|value| *value >= threshold)
        .unwrap_or(peak);
    let last = values
        .iter()
        .rposition(|value| *value >= threshold)
        .unwrap_or(peak);
    times[last] - times[first]
}

fn median_or_infinity(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::INFINITY;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    }
}

struct Targets<B: Backend> {
    truth_log: Tensor<B, 2>,
    time_fraction: Tensor<B, 2>,
    truth_relative_peak: Tensor<B, 2>,
    observed_log: Tensor<B, 2>,
    observed_weight: Tensor<B, 2>,
    train_weight: Tensor<B, 2>,
}

impl<B: Backend> Targets<B> {
    fn new(corpus: &SyntheticCorpus, draws: usize, device: &B::Device) -> Self {
        let (profiles, times) = corpus.observed.concentration.dim();
        let mut truth_log = Vec::with_capacity(draws * profiles * times);
        let mut time_fraction = Vec::with_capacity(draws * profiles * times);
        let mut truth_relative_peak = Vec::with_capacity(draws * profiles * times);
        let mut observed_log = Vec::with_capacity(draws * profiles * times);
        let mut observed_weight = Vec::with_capacity(draws * profiles * times);
        let mut train_weight = Vec::with_capacity(draws * profiles * times);
        for _draw in 0..draws {
            for profile in 0..profiles {
                let train =
                    (corpus.profiles[profile].partition == CorpusPartition::Train) as u8 as f32;
                let last_time = corpus.observed.actual_time[[profile, times - 1]].max(1.0);
                let truth_peak = corpus
                    .truth
                    .concentration
                    .row(profile)
                    .iter()
                    .copied()
                    .fold(1e-12_f64, f64::max);
                for time in 0..times {
                    let truth = corpus.truth.concentration[[profile, time]].max(1e-12);
                    truth_log.push(truth.ln() as f32);
                    time_fraction
                        .push((corpus.observed.actual_time[[profile, time]] / last_time) as f32);
                    truth_relative_peak.push((truth / truth_peak) as f32);
                    let quantifiable = corpus.observed.observed[[profile, time]]
                        && !corpus.observed.blq[[profile, time]]
                        && !corpus.observed.missing[[profile, time]];
                    observed_log.push(if quantifiable {
                        corpus.observed.concentration[[profile, time]]
                            .max(1e-12)
                            .ln() as f32
                    } else {
                        0.0
                    });
                    observed_weight.push(quantifiable as u8 as f32);
                    train_weight.push(train);
                }
            }
        }
        let tensor =
            |values| Tensor::from_data(TensorData::new(values, [draws * profiles, times]), device);
        Self {
            truth_log: tensor(truth_log),
            time_fraction: tensor(time_fraction),
            truth_relative_peak: tensor(truth_relative_peak),
            observed_log: tensor(observed_log),
            observed_weight: tensor(observed_weight),
            train_weight: tensor(train_weight),
        }
    }
}

fn training_loss<B: burn::tensor::backend::AutodiffBackend>(
    output: &super::EmpiricalOdeOutput<B>,
    target: &Targets<B>,
    config: &EmpiricalOdeTrainingConfig,
) -> Tensor<B, 1> {
    let predicted_log = output.clean_concentration.clone().clamp_min(1e-12).log();
    let point_importance = Tensor::ones_like(&target.time_fraction)
        + (Tensor::ones_like(&target.time_fraction) - target.time_fraction.clone())
            .powf_scalar(2.0)
            * config.early_phase_weight
        + target.truth_relative_peak.clone().powf_scalar(4.0) * config.peak_region_weight;
    let clean_weight = target.train_weight.clone() * point_importance;
    let clean = ((predicted_log.clone() - target.truth_log.clone()).powf_scalar(2.0)
        * clean_weight.clone())
    .sum()
        / clean_weight.sum().clamp_min(1.0);
    let observed_weight = target.observed_weight.clone() * target.train_weight.clone();
    let observed_residual = predicted_log.clone() - target.observed_log.clone();
    // Clipped quadratic anchoring keeps all observations in the objective without
    // allowing deliberate gross corruptions to dominate the clean synthetic target.
    let observed = (observed_residual.powf_scalar(2.0).clamp_max(1.0) * observed_weight.clone())
        .sum()
        / observed_weight.sum().clamp_min(1.0);
    let [lanes, times] = output.normalized_state.dims();
    let profile_weight = target.train_weight.clone().slice_dim(1, 0..1);
    let peak_value = ((predicted_log.clone().max_dim(1) - target.truth_log.clone().max_dim(1))
        .powf_scalar(2.0)
        * profile_weight.clone())
    .sum()
        / profile_weight.clone().sum().clamp_min(1.0);
    let predicted_peak_weight =
        burn::tensor::activation::softmax(predicted_log.clone().mul_scalar(8.0), 1);
    let truth_peak_weight =
        burn::tensor::activation::softmax(target.truth_log.clone().mul_scalar(8.0), 1);
    let predicted_tmax = (predicted_peak_weight * target.time_fraction.clone()).sum_dim(1);
    let truth_tmax = (truth_peak_weight * target.time_fraction.clone()).sum_dim(1);
    let peak_time = ((predicted_tmax - truth_tmax).powf_scalar(2.0) * profile_weight.clone()).sum()
        / profile_weight.sum().clamp_min(1.0);
    let curvature = if times >= 3 {
        let left = output.normalized_state.clone().slice_dim(1, 0..times - 2);
        let middle = output.normalized_state.clone().slice_dim(1, 1..times - 1);
        let right = output.normalized_state.clone().slice_dim(1, 2..times);
        let weight = target.train_weight.clone().slice_dim(1, 1..times - 1);
        let second = middle * 2.0 - left - right;
        (second.powf_scalar(2.0) * weight.clone()).sum() / weight.sum().clamp_min(1.0)
    } else {
        Tensor::zeros([1], &output.normalized_state.device())
    };
    let kl = (output.latent_mean.clone().powf_scalar(2.0)
        + output.latent_log_sd.clone().mul_scalar(2.0).exp()
        - 1.0
        - output.latent_log_sd.clone().mul_scalar(2.0))
    .mean()
        * 0.5;
    let _ = lanes;
    clean * config.clean_curve_weight
        + observed * config.observed_anchor_weight
        + peak_value * config.peak_value_weight
        + peak_time * config.peak_time_weight
        + curvature * config.state_curvature_weight
        + kl * config.kl_weight
}

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use super::*;
    use crate::data::{generate_synthetic_corpus, SyntheticCorpusConfig};

    #[test]
    fn short_empirical_ode_training_is_finite_and_has_multi_states() {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 40,
            samples_per_profile: 6,
            subjects_per_compound: 2,
            max_time: 12.0,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();
        let model = EmpiricalOdeConfig {
            hidden_size: 12,
            latent_size: 4,
            derivative_hidden_size: 12,
            substeps_per_interval: 2,
            state_dimension: 3,
            ..EmpiricalOdeConfig::default()
        };
        let training = EmpiricalOdeTrainingConfig {
            epochs: 3,
            posterior_draws: 2,
            ..EmpiricalOdeTrainingConfig::default()
        };
        let (_, report) = train_empirical_ode_synthetic(&corpus, &model, &training).unwrap();
        assert!(report.initial_loss.is_finite());
        assert!(report.final_loss.is_finite());
        assert_eq!(report.state_dimension, 3);
        assert!(report.structural_pk_parameters.is_empty());
    }

    #[test]
    fn short_empirical_ode_training_with_meta_adaptation() {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 40,
            samples_per_profile: 6,
            subjects_per_compound: 2,
            max_time: 12.0,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();
        let model = EmpiricalOdeConfig {
            hidden_size: 12,
            latent_size: 4,
            derivative_hidden_size: 12,
            substeps_per_interval: 2,
            state_dimension: 2,
            ..EmpiricalOdeConfig::default()
        };
        let training = EmpiricalOdeTrainingConfig {
            epochs: 2,
            posterior_draws: 2,
            meta_adaptation_steps: 2,
            meta_adaptation_learning_rate: 0.05,
            ..EmpiricalOdeTrainingConfig::default()
        };
        let (_, report) = train_empirical_ode_synthetic(&corpus, &model, &training).unwrap();
        assert!(report.initial_loss.is_finite());
        assert!(report.final_loss.is_finite());
        assert_eq!(report.state_dimension, 2);
    }
}
