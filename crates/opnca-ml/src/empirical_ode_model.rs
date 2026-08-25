//! Empirical one-state neural ODE for within-support profile reconstruction.
//!
//! Unlike `pk_ode_model`, this module has no clearance, volume, absorption, lag,
//! bioavailability, depot, or peripheral-state parameterization. A complete-profile
//! encoder conditions a non-autonomous derivative field for one normalized
//! concentration state. Route/event values are inputs to that field, not structural
//! PK equations. The solver is used only inside declared observation support.

use std::ops::Range;
use std::path::Path;

use burn::backend::Flex;
use burn::module::Module;
use burn::nn::{Gru, GruConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::TensorData;
use ndarray::Array3;
use opnca_types::Route;
use serde::{Deserialize, Serialize};

use crate::burn_model::{
    initialize_flex_f32, prepare_host_batch_for_model, sha256, NpForwardInput, PreparedHostBatch,
};
use crate::endpoints::ENDPOINT_INPUT_FEATURES;
use crate::reconstruction::{
    completed_tile_from_draws, resolve_query_grid, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, ReconstructionProvenance,
    ReconstructionRequest, ReconstructionTile,
};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmpiricalOdeConfig {
    pub input_features: usize,
    pub hidden_size: usize,
    pub latent_size: usize,
    pub derivative_hidden_size: usize,
    pub substeps_per_interval: usize,
    /// Bound on `dz/dt` for the normalized concentration coordinate, with `t` in
    /// hours. This is a numerical regularizer, not a pharmacokinetic parameter bound.
    pub maximum_absolute_derivative: f32,
    pub minimum_observation_log_sd: f32,
    pub maximum_observation_log_sd: f32,
    pub endpoint_conditioning: bool,
    /// Learn a masked attention pool over complete-profile observations. Older v1
    /// manifests deserialize to mean pooling so their checkpoints remain readable.
    #[serde(default)]
    pub attention_pooling: bool,
    /// Encode observations in declared time order before pooling, allowing the
    /// context to distinguish rising, peak, and declining sequences.
    #[serde(default)]
    pub temporal_encoder: bool,
    /// Integrate relative log-concentration for legacy v1 checkpoints. New models
    /// integrate nonnegative relative concentration so extravascular and infusion
    /// trajectories can rise continuously from an exact zero boundary.
    #[serde(default = "legacy_log_concentration_state")]
    pub log_concentration_state: bool,
    /// Robustly calibrate one multiplicative trajectory scale from all positive
    /// within-support observations after ODE integration. This cannot alter shape.
    #[serde(default = "default_profile_scale_adaptation")]
    pub profile_scale_adaptation: bool,
}

const fn default_profile_scale_adaptation() -> bool {
    true
}

const fn legacy_log_concentration_state() -> bool {
    true
}

impl Default for EmpiricalOdeConfig {
    fn default() -> Self {
        Self {
            input_features: 12,
            hidden_size: 64,
            latent_size: 16,
            derivative_hidden_size: 64,
            substeps_per_interval: 4,
            maximum_absolute_derivative: 12.0,
            minimum_observation_log_sd: -5.0,
            maximum_observation_log_sd: 2.0,
            endpoint_conditioning: true,
            attention_pooling: true,
            temporal_encoder: true,
            log_concentration_state: false,
            profile_scale_adaptation: true,
        }
    }
}

impl EmpiricalOdeConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.input_features < 12
            || self.hidden_size == 0
            || self.latent_size == 0
            || self.derivative_hidden_size == 0
            || self.substeps_per_interval == 0
            || !self.maximum_absolute_derivative.is_finite()
            || self.maximum_absolute_derivative <= 0.0
            || !self.minimum_observation_log_sd.is_finite()
            || !self.maximum_observation_log_sd.is_finite()
            || self.minimum_observation_log_sd >= self.maximum_observation_log_sd
        {
            return Err(MlError::InvalidRequest(
                "invalid empirical neural-ODE dimensions, solver, derivative, or noise bounds"
                    .into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct EmpiricalNeuralOde<B: Backend> {
    context_input: Linear<B>,
    context_hidden: Linear<B>,
    context_gru: Option<Gru<B>>,
    context_attention: Option<Linear<B>>,
    endpoint_input: Option<Linear<B>>,
    latent_parameters: Linear<B>,
    initial_state: Linear<B>,
    derivative_hidden: Linear<B>,
    derivative_output: Linear<B>,
    observation_noise: Linear<B>,
    hidden_size: usize,
    latent_size: usize,
    substeps_per_interval: usize,
    maximum_absolute_derivative: f32,
    minimum_observation_log_sd: f32,
    maximum_observation_log_sd: f32,
    log_concentration_state: bool,
}

#[derive(Debug, Clone)]
pub struct EmpiricalOdeInput<B: Backend> {
    pub encoded: NpForwardInput<B>,
    pub actual_time: Tensor<B, 2>,
    pub time_scale: Tensor<B, 2>,
    pub concentration_scale: Tensor<B, 2>,
    pub log_dose: Tensor<B, 2>,
    pub intravenous_bolus: Tensor<B, 2>,
    pub intravenous_infusion: Tensor<B, 2>,
    pub extravascular: Tensor<B, 2>,
    pub infusion_duration: Tensor<B, 2>,
}

#[derive(Debug, Clone)]
pub struct EmpiricalOdeOutput<B: Backend> {
    pub clean_concentration: Tensor<B, 2>,
    pub normalized_state: Tensor<B, 2>,
    pub observation_log_sd: Tensor<B, 2>,
    pub latent_mean: Tensor<B, 2>,
    pub latent_log_sd: Tensor<B, 2>,
}

impl<B: Backend> EmpiricalNeuralOde<B> {
    pub fn new(config: &EmpiricalOdeConfig, device: &B::Device) -> Result<Self, MlError> {
        config.validate()?;
        let embedding_size = config.hidden_size + config.latent_size;
        // State, normalized time, log dose, three routes, infusion-active, and
        // normalized infusion duration add eight non-embedding derivative features.
        let derivative_features = embedding_size + 8;
        Ok(Self {
            context_input: LinearConfig::new(config.input_features, config.hidden_size)
                .init(device),
            context_hidden: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            context_gru: config.temporal_encoder.then(|| {
                GruConfig::new(config.hidden_size, config.hidden_size, true)
                    .with_clip(Some(5.0))
                    .init(device)
            }),
            context_attention: config
                .attention_pooling
                .then(|| LinearConfig::new(config.hidden_size, 1).init(device)),
            endpoint_input: config.endpoint_conditioning.then(|| {
                LinearConfig::new(ENDPOINT_INPUT_FEATURES, config.hidden_size).init(device)
            }),
            latent_parameters: LinearConfig::new(config.hidden_size, config.latent_size * 2)
                .init(device),
            initial_state: LinearConfig::new(embedding_size, 1).init(device),
            derivative_hidden: LinearConfig::new(
                derivative_features,
                config.derivative_hidden_size,
            )
            .init(device),
            derivative_output: LinearConfig::new(config.derivative_hidden_size, 1).init(device),
            observation_noise: LinearConfig::new(config.hidden_size, 1).init(device),
            hidden_size: config.hidden_size,
            latent_size: config.latent_size,
            substeps_per_interval: config.substeps_per_interval,
            maximum_absolute_derivative: config.maximum_absolute_derivative,
            minimum_observation_log_sd: config.minimum_observation_log_sd,
            maximum_observation_log_sd: config.maximum_observation_log_sd,
            log_concentration_state: config.log_concentration_state,
        })
    }

    pub fn forward(&self, input: EmpiricalOdeInput<B>) -> EmpiricalOdeOutput<B> {
        let [batch, output_times] = input.actual_time.dims();
        let context = burn::tensor::activation::gelu(
            self.context_input.forward(input.encoded.context.clone()),
        );
        let information_weight = input.encoded.information_weight.clone();
        let context = if let Some(gru) = &self.context_gru {
            let transformed = burn::tensor::activation::gelu(self.context_hidden.forward(context));
            gru.forward(transformed * information_weight.clone(), None)
        } else {
            burn::tensor::activation::gelu(self.context_hidden.forward(context))
        };
        let pooling_weight = self.context_attention.as_ref().map_or_else(
            || information_weight.clone(),
            |attention| {
                attention.forward(context.clone()).clamp(-8.0, 8.0).exp()
                    * information_weight.clone()
            },
        );
        let weighted = context * pooling_weight.clone();
        let denominator =
            pooling_weight
                .sum_dim(1)
                .clamp_min(1.0)
                .expand([batch, 1, self.hidden_size]);
        let mut pooled = (weighted.sum_dim(1) / denominator).squeeze_dim::<2>(1);
        if let Some(endpoint_input) = &self.endpoint_input {
            pooled = pooled
                + burn::tensor::activation::gelu(
                    endpoint_input.forward(input.encoded.endpoint_summary.clone()),
                );
        }
        let latent = self.latent_parameters.forward(pooled.clone());
        let latent_mean = latent.clone().slice_dim(1, 0..self.latent_size);
        let latent_log_sd = latent
            .slice_dim(1, self.latent_size..self.latent_size * 2)
            .clamp(-7.0, 3.0);
        let sampled_latent = latent_mean.clone()
            + latent_log_sd.clone().exp() * input.encoded.latent_epsilon.clone();
        let embedding = Tensor::cat(vec![pooled.clone(), sampled_latent], 1);
        let predicted_initial = self.initial_state.forward(embedding.clone());
        let first_time = input.actual_time.clone().slice_dim(1, 0..1);
        let known_zero = first_time.lower_equal_elem(0.0).float()
            * (input.intravenous_infusion.clone() + input.extravascular.clone());
        let mut state = if self.log_concentration_state {
            predicted_initial
        } else {
            burn::tensor::activation::softplus(predicted_initial, 1.0)
                * input.intravenous_bolus.clone()
        };
        let mut states = vec![state.clone()];
        for output in 1..output_times {
            let left = input.actual_time.clone().slice_dim(1, output - 1..output);
            let right = input.actual_time.clone().slice_dim(1, output..output + 1);
            let step = (right - left.clone()) / self.substeps_per_interval as f64;
            for substep in 0..self.substeps_per_interval {
                let at = left.clone() + step.clone() * substep as f64;
                state = self.rk4_step(state, at, step.clone(), &embedding, &input);
                state = if self.log_concentration_state {
                    state.clamp(-30.0, 10.0)
                } else {
                    state.clamp(0.0, 30.0)
                };
            }
            states.push(state.clone());
        }
        let normalized_state = Tensor::cat(states, 1);
        let normalized_concentration = if self.log_concentration_state {
            normalized_state.clone().exp()
        } else {
            normalized_state.clone()
        };
        let raw_concentration =
            input.concentration_scale.expand([batch, output_times]) * normalized_concentration;
        let first_concentration = raw_concentration.clone().slice_dim(1, 0..1)
            * (Tensor::ones_like(&known_zero) - known_zero.clone())
            + known_zero * 1e-12;
        let clean_concentration = if output_times > 1 {
            Tensor::cat(
                vec![
                    first_concentration,
                    raw_concentration.slice_dim(1, 1..output_times),
                ],
                1,
            )
        } else {
            first_concentration
        };
        let observation_log_sd = self
            .observation_noise
            .forward(pooled)
            .clamp(
                self.minimum_observation_log_sd,
                self.maximum_observation_log_sd,
            )
            .expand([batch, output_times]);
        EmpiricalOdeOutput {
            clean_concentration: clean_concentration.clamp_min(1e-12),
            normalized_state,
            observation_log_sd,
            latent_mean,
            latent_log_sd,
        }
    }

    fn rk4_step(
        &self,
        state: Tensor<B, 2>,
        time: Tensor<B, 2>,
        step: Tensor<B, 2>,
        embedding: &Tensor<B, 2>,
        input: &EmpiricalOdeInput<B>,
    ) -> Tensor<B, 2> {
        let half = step.clone() * 0.5;
        let k1 = self.derivative(state.clone(), time.clone(), embedding, input);
        let k2 = self.derivative(
            state.clone() + k1.clone() * half.clone(),
            time.clone() + half.clone(),
            embedding,
            input,
        );
        let k3 = self.derivative(
            state.clone() + k2.clone() * half.clone(),
            time.clone() + half,
            embedding,
            input,
        );
        let k4 = self.derivative(
            state.clone() + k3.clone() * step.clone(),
            time + step.clone(),
            embedding,
            input,
        );
        state + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * step / 6.0
    }

    fn derivative(
        &self,
        state: Tensor<B, 2>,
        actual_time: Tensor<B, 2>,
        embedding: &Tensor<B, 2>,
        input: &EmpiricalOdeInput<B>,
    ) -> Tensor<B, 2> {
        let normalized_time = actual_time.clone() / input.time_scale.clone();
        let normalized_duration = input.infusion_duration.clone() / input.time_scale.clone();
        let infusion_active = actual_time.clone().greater_equal_elem(0.0).float()
            * actual_time.lower(input.infusion_duration.clone()).float()
            * input.intravenous_infusion.clone();
        let features = Tensor::cat(
            vec![
                state,
                normalized_time,
                input.log_dose.clone(),
                input.intravenous_bolus.clone(),
                input.intravenous_infusion.clone(),
                input.extravascular.clone(),
                infusion_active,
                normalized_duration,
                embedding.clone(),
            ],
            1,
        );
        let hidden = burn::tensor::activation::gelu(self.derivative_hidden.forward(features));
        burn::tensor::activation::tanh(self.derivative_output.forward(hidden))
            * self.maximum_absolute_derivative
    }
}

pub struct EmpiricalOdeReconstructor {
    model: EmpiricalNeuralOde<Flex>,
    device: Device<Flex>,
    config: EmpiricalOdeConfig,
    checkpoint_sha256: String,
    training_manifest_sha256: String,
}

impl EmpiricalOdeReconstructor {
    pub fn new_untrained(config: EmpiricalOdeConfig, seed: u64) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        Flex::seed(&device, seed);
        let model = EmpiricalNeuralOde::new(&config, &device)?;
        let bytes = checkpoint_bytes(&model)?;
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256: sha256(b"untrained-empirical-neural-ode"),
        })
    }

    pub fn from_checkpoint(
        path: &Path,
        config: EmpiricalOdeConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let bytes = std::fs::read(path).map_err(|error| {
            MlError::Artifact(format!("cannot read {}: {error}", path.display()))
        })?;
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        let mut model = EmpiricalNeuralOde::new(&config, &device)?;
        let mut store = SafetensorsStore::from_bytes(Some(bytes.clone()));
        let applied = model
            .load_from(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        if !applied.is_success() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(MlError::Artifact(format!(
                "checkpoint does not exactly match the empirical neural ODE: {applied}"
            )));
        }
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), MlError> {
        let mut store = SafetensorsStore::from_file(path);
        self.model
            .save_into(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))
    }

    pub fn model(&self) -> &EmpiricalNeuralOde<Flex> {
        &self.model
    }

    #[cfg(feature = "training")]
    fn from_trained_parts(
        model: EmpiricalNeuralOde<Flex>,
        config: EmpiricalOdeConfig,
        checkpoint_sha256: String,
        training_manifest_sha256: String,
    ) -> Self {
        Self {
            model,
            device: Device::<Flex>::default(),
            config,
            checkpoint_sha256,
            training_manifest_sha256,
        }
    }
}

impl ProfileReconstructor for EmpiricalOdeReconstructor {
    type Error = MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        validate_request(request, &draw_range, self.config.endpoint_conditioning)?;
        let prepared = prepare_host_batch_for_model(
            request,
            draw_range.clone(),
            self.config.latent_size,
            true,
            false,
        )?;
        let output = self
            .model
            .forward(prepare_empirical_input(request, &prepared, &self.device)?);
        let mut clean = output
            .clean_concentration
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        if self.config.profile_scale_adaptation {
            adapt_profile_scale(request, &prepared, &mut clean, draw_range.len());
        }
        let log_sd = output
            .observation_log_sd
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let latent_sd = output
            .latent_log_sd
            .exp()
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let profiles = request.batch.concentration.dim().0;
        let draws_count = draw_range.len();
        let mut draws = Array3::zeros((draws_count, profiles, prepared.max_query_time));
        for draw in 0..draws_count {
            for profile in 0..profiles {
                let lane = draw * profiles + profile;
                for time in 0..prepared.max_query_time {
                    draws[[draw, profile, time]] =
                        clean[lane * prepared.max_query_time + time] as f64;
                }
            }
        }
        let mut diagnostics = prepared.diagnostics;
        for (profile, diagnostic) in diagnostics.iter_mut().enumerate() {
            let offset = profile * self.config.latent_size;
            diagnostic.posterior_latent_sd = Some(
                latent_sd[offset..offset + self.config.latent_size]
                    .iter()
                    .map(|value| *value as f64)
                    .sum::<f64>()
                    / self.config.latent_size as f64,
            );
        }
        let mut tile = completed_tile_from_draws(
            request.batch,
            &prepared.query_grid,
            draws,
            draw_range.start,
            diagnostics,
        )?;
        let shape = (draws_count * profiles, prepared.max_query_time);
        let mut noise = ndarray::Array2::from_elem(shape, f64::NAN);
        let mut contamination = noise.clone();
        let mut reliability = noise.clone();
        let mut residual = noise.clone();
        for lane in 0..draws_count * profiles {
            let profile = lane % profiles;
            for query in 0..prepared.query_grid[profile].len() {
                let flat = lane * prepared.max_query_time + query;
                noise[[lane, query]] = log_sd[flat] as f64;
                let query_time = prepared.query_grid[profile][query];
                if let Some(source) = (0..request.batch.concentration.dim().1).find(|&time| {
                    !request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.actual_time[[profile, time]] == query_time
                }) {
                    let value = request.batch.concentration[[profile, source]]
                        .max(1e-12)
                        .ln()
                        - (clean[flat] as f64).max(1e-12).ln();
                    residual[[lane, query]] = value;
                    let scale = (log_sd[flat] as f64).exp().max(0.05);
                    let probability = 1.0 / (1.0 + (-(value.abs() / scale - 2.5)).exp());
                    contamination[[lane, query]] = probability;
                    reliability[[lane, query]] = 1.0 - probability;
                }
            }
        }
        tile.point_diagnostics = Some(PointReliabilityDiagnostics {
            observation_log_sd: noise,
            contamination_probability: contamination,
            reliability_weight: reliability,
            log_residual: residual,
        });
        Ok(tile)
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        let grid = resolve_query_grid(request.batch, request.query_grid)?;
        let config = serde_json::to_vec(&self.config)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        let grid_bytes =
            serde_json::to_vec(&grid).map_err(|error| MlError::Artifact(error.to_string()))?;
        let endpoint_conditioning = request.endpoint_conditioning.map(|endpoints| {
            let bytes =
                serde_json::to_vec(endpoints).expect("endpoint serialization is infallible");
            EndpointConditioningProvenance {
                source: endpoints.source.clone(),
                interval_probability: endpoints.interval_probability,
                tensor_sha256: sha256(&bytes),
            }
        });
        Ok(ReconstructionProvenance {
            model_name: "empirical-one-state-neural-ode".into(),
            model_version: if self.config.temporal_encoder {
                "empirical-one-state-neural-ode/v3"
            } else if self.config.attention_pooling || !self.config.log_concentration_state {
                "empirical-one-state-neural-ode/v2"
            } else {
                "empirical-one-state-neural-ode/v1"
            }
            .into(),
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            config_sha256: sha256(&config),
            burn_version: Some("0.21.0".into()),
            backend: "burn-flex-cpu".into(),
            inference_precision: "f32".into(),
            nca_precision: "f64".into(),
            seed: request.seed,
            draws_requested: request.draws,
            draw_tile_size: request.draw_tile_size,
            query_grid: request.query_grid.clone(),
            query_grid_sha256: sha256(&grid_bytes),
            training_manifest_sha256: self.training_manifest_sha256.clone(),
            endpoint_conditioning,
        })
    }
}

pub(crate) fn prepare_empirical_input<B: Backend>(
    request: &ReconstructionRequest<'_>,
    prepared: &PreparedHostBatch,
    device: &B::Device,
) -> Result<EmpiricalOdeInput<B>, MlError> {
    let profiles = request.batch.concentration.dim().0;
    let draws = prepared.lanes / profiles;
    let mut actual_time = vec![0.0f32; prepared.lanes * prepared.max_query_time];
    let mut time_scale = Vec::with_capacity(prepared.lanes);
    let mut concentration_scale = Vec::with_capacity(prepared.lanes);
    let mut log_dose = Vec::with_capacity(prepared.lanes);
    let mut bolus = Vec::with_capacity(prepared.lanes);
    let mut infusion = Vec::with_capacity(prepared.lanes);
    let mut oral = Vec::with_capacity(prepared.lanes);
    let mut duration = Vec::with_capacity(prepared.lanes);
    for draw in 0..draws {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            let grid = &prepared.query_grid[profile];
            let last = *grid.last().expect("validated query grid");
            for time in 0..prepared.max_query_time {
                actual_time[lane * prepared.max_query_time + time] =
                    grid.get(time).copied().unwrap_or(last) as f32;
            }
            let scale_time = grid.iter().map(|value| value.abs()).fold(1.0, f64::max);
            let mut positive = (0..request.batch.concentration.dim().1)
                .filter(|&time| {
                    !request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.concentration[[profile, time]] > 0.0
                })
                .map(|time| request.batch.concentration[[profile, time]])
                .collect::<Vec<_>>();
            positive.sort_by(f64::total_cmp);
            let scale_concentration = positive
                .get(positive.len() / 2)
                .copied()
                .unwrap_or(1.0)
                .max(1e-6);
            let route = request.batch.metadata.route[profile];
            time_scale.push(scale_time as f32);
            concentration_scale.push(scale_concentration as f32);
            log_dose.push(request.batch.metadata.dose[[profile, 0]].max(1e-12).ln() as f32);
            bolus.push((route == Route::IntravenousBolus) as u8 as f32);
            infusion.push((route == Route::IntravenousInfusion) as u8 as f32);
            oral.push((route == Route::Extravascular) as u8 as f32);
            duration.push(
                request
                    .batch
                    .metadata
                    .infusion_duration
                    .as_ref()
                    .map_or(0.0, |values| values[[profile, 0]]) as f32,
            );
        }
    }
    let column = |values| Tensor::from_data(TensorData::new(values, [prepared.lanes, 1]), device);
    Ok(EmpiricalOdeInput {
        encoded: prepared.to_burn(device),
        actual_time: Tensor::from_data(
            TensorData::new(actual_time, [prepared.lanes, prepared.max_query_time]),
            device,
        ),
        time_scale: column(time_scale),
        concentration_scale: column(concentration_scale),
        log_dose: column(log_dose),
        intravenous_bolus: column(bolus),
        intravenous_infusion: column(infusion),
        extravascular: column(oral),
        infusion_duration: column(duration),
    })
}

fn validate_request(
    request: &ReconstructionRequest<'_>,
    draw_range: &Range<usize>,
    endpoint_conditioning: bool,
) -> Result<(), MlError> {
    request.validate()?;
    if endpoint_conditioning && request.endpoint_conditioning.is_none() {
        return Err(MlError::InvalidRequest(
            "empirical neural ODE requires endpoint conditioning for this checkpoint".into(),
        ));
    }
    if draw_range.start >= draw_range.end || draw_range.end > request.draws {
        return Err(MlError::InvalidRequest(
            "draw tile range must be nonempty and within requested draws".into(),
        ));
    }
    Ok(())
}

fn adapt_profile_scale(
    request: &ReconstructionRequest<'_>,
    prepared: &PreparedHostBatch,
    clean: &mut [f32],
    draws: usize,
) {
    let profiles = request.batch.concentration.dim().0;
    for draw in 0..draws {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            let mut log_ratios = prepared.query_grid[profile]
                .iter()
                .enumerate()
                .filter_map(|(query, &query_time)| {
                    let source = (0..request.batch.concentration.dim().1).find(|&time| {
                        !request.batch.structural[[profile, time]]
                            && request.batch.observed[[profile, time]]
                            && !request.batch.blq[[profile, time]]
                            && !request.batch.missing[[profile, time]]
                            && !request.batch.excluded[[profile, time]]
                            && request.batch.actual_time[[profile, time]] == query_time
                            && request.batch.concentration[[profile, time]] > 0.0
                    })?;
                    let predicted = clean[lane * prepared.max_query_time + query] as f64;
                    (predicted > 0.0 && predicted.is_finite())
                        .then(|| (request.batch.concentration[[profile, source]] / predicted).ln())
                })
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            if log_ratios.is_empty() {
                continue;
            }
            log_ratios.sort_by(f64::total_cmp);
            let middle = log_ratios.len() / 2;
            let correction = if log_ratios.len().is_multiple_of(2) {
                (log_ratios[middle - 1] + log_ratios[middle]) * 0.5
            } else {
                log_ratios[middle]
            }
            .clamp(-2.0, 2.0)
            .exp() as f32;
            for query in 0..prepared.query_grid[profile].len() {
                clean[lane * prepared.max_query_time + query] *= correction;
            }
        }
    }
}

fn checkpoint_bytes<B: Backend>(model: &EmpiricalNeuralOde<B>) -> Result<Vec<u8>, MlError> {
    let mut store = SafetensorsStore::from_bytes(None);
    model
        .save_into(&mut store)
        .map_err(|error| MlError::Artifact(error.to_string()))?;
    store
        .get_bytes()
        .map_err(|error| MlError::Artifact(error.to_string()))
}

#[cfg(feature = "training")]
pub mod training;
