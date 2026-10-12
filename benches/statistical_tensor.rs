//! Criterion benchmarks for tensor-native bioequivalence and multi-tiered outlier routines.
//!
//! Evaluates scaling across subjects (N = 24..1024):
//! 1. Crossover Bioequivalence (Tensor Orthogonal Contrast Projections vs Reference Profile Loop).
//! 2. Fast Wild Bootstrap Resampling (1,000 and 10,000 iterations).
//! 3. Observation-Level Outlier Screening (6 statistical rules).
//! 4. Trajectory-Level Regularized Mahalanobis Distance.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference;
use opnca_reference_engine::outliers::{
    detect_trajectory_outliers_reference, screen_observation_outliers_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::bioequivalence::{evaluate_bioequivalence, wild_bootstrap_bioequivalence};
use opnca_tensor_engine::outliers::{detect_trajectory_outliers, screen_observation_outliers};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, BioequivalenceCriteria, CrossoverDesignSpec,
    CrossoverDesignType, MetricId, OutlierScale, PointOutlierRule, ProfileId, Route,
    UnitSpecification,
};

fn generate_benchmark_batch(n_subjects: usize) -> (BatchInput, CrossoverDesignSpec) {
    let n_profiles = n_subjects * 2;
    let n_time = 8;
    let times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];

    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));

    let mut subject_sequence = Vec::with_capacity(n_subjects);
    let mut profile_subject = Vec::with_capacity(n_profiles);
    let mut profile_period = Vec::with_capacity(n_profiles);
    let mut profile_treatment = Vec::with_capacity(n_profiles);

    for s in 0..n_subjects {
        let seq = s % 2;
        subject_sequence.push(seq);

        for p in 0..2 {
            let prof_idx = s * 2 + p;
            profile_subject.push(s);
            profile_period.push(p);

            let is_test = (seq == 0 && p == 1) || (seq == 1 && p == 0);
            let trt = if is_test { "T" } else { "R" };
            profile_treatment.push(trt.to_string());

            let scale = if is_test { 1.05 } else { 1.0 };
            let subj_effect = 1.0 + 0.05 * (s as f64) / (n_subjects as f64);

            for (t_idx, &t) in times.iter().enumerate() {
                actual_time[[prof_idx, t_idx]] = t;
                let c =
                    scale * subj_effect * 15.0 * (-(0.12 * t)).exp() * (1.0 - (-(1.5 * t)).exp());
                concentration[[prof_idx, t_idx]] = c.max(0.0);
            }
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    };

    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::TwoByTwo,
        sequences: vec!["RT".into(), "TR".into()],
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    };

    (batch, design)
}

fn bench_crossover_bioequivalence(c: &mut Criterion) {
    let mut group = c.benchmark_group("crossover_bioequivalence");
    let criteria = BioequivalenceCriteria::default();

    for &n_subjects in &[24usize, 96, 384, 1024] {
        let (batch, design) = generate_benchmark_batch(n_subjects);

        group.bench_function(BenchmarkId::new("tensor_projection", n_subjects), |b| {
            b.iter(|| {
                evaluate_bioequivalence(
                    &te(),
                    &batch,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &ExposureSpec::default(),
                )
                .unwrap()
            })
        });

        group.bench_function(
            BenchmarkId::new("reference_profile_loop", n_subjects),
            |b| {
                b.iter(|| {
                    evaluate_bioequivalence_reference(
                        &re(),
                        &batch,
                        &design,
                        &criteria,
                        MetricId::AucLast,
                        &ExposureSpec::default(),
                    )
                    .unwrap()
                })
            },
        );
    }
    group.finish();
}

fn bench_wild_bootstrap(c: &mut Criterion) {
    let mut group = c.benchmark_group("wild_bootstrap_resampling");
    let criteria = BioequivalenceCriteria::default();

    for &n_subjects in &[24usize, 96, 384] {
        let (batch, design) = generate_benchmark_batch(n_subjects);

        group.bench_function(BenchmarkId::new("bootstrap_1k_reps", n_subjects), |b| {
            b.iter(|| {
                wild_bootstrap_bioequivalence(
                    &te(),
                    &batch,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    1000,
                    20_260_827,
                    &ExposureSpec::default(),
                )
                .unwrap()
            })
        });

        group.bench_function(BenchmarkId::new("bootstrap_10k_reps", n_subjects), |b| {
            b.iter(|| {
                wild_bootstrap_bioequivalence(
                    &te(),
                    &batch,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    10000,
                    20_260_827,
                    &ExposureSpec::default(),
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

fn bench_outlier_screening(c: &mut Criterion) {
    let mut group = c.benchmark_group("observation_outlier_screening");
    let rules = [
        PointOutlierRule::ZScore { threshold: 3.0 },
        PointOutlierRule::RobustMad { threshold: 3.0 },
        PointOutlierRule::TukeyIqr { multiplier: 1.5 },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
        PointOutlierRule::Grubbs { alpha: 0.05 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 25.0,
        },
    ];

    for &n_subjects in &[24usize, 96, 384, 1024] {
        let (batch, _) = generate_benchmark_batch(n_subjects);

        group.bench_function(
            BenchmarkId::new("tensor_point_screening", n_subjects * 2),
            |b| {
                b.iter(|| {
                    screen_observation_outliers(&batch, &rules, OutlierScale::Identity).unwrap()
                })
            },
        );

        group.bench_function(
            BenchmarkId::new("reference_point_screening", n_subjects * 2),
            |b| {
                b.iter(|| {
                    screen_observation_outliers_reference(&batch, &rules, OutlierScale::Identity)
                })
            },
        );
    }
    group.finish();
}

fn bench_trajectory_mahalanobis(c: &mut Criterion) {
    let mut group = c.benchmark_group("trajectory_mahalanobis_distance");

    for &n_subjects in &[24usize, 96, 384, 1024] {
        let (batch, _) = generate_benchmark_batch(n_subjects);

        group.bench_function(
            BenchmarkId::new("tensor_mahalanobis", n_subjects * 2),
            |b| {
                b.iter(|| {
                    detect_trajectory_outliers(
                        &te(),
                        &batch,
                        0.90,
                        OutlierScale::Identity,
                        &ExposureSpec::default(),
                    )
                    .unwrap()
                })
            },
        );

        group.bench_function(
            BenchmarkId::new("reference_mahalanobis", n_subjects * 2),
            |b| {
                b.iter(|| {
                    detect_trajectory_outliers_reference(
                        &re(),
                        &batch,
                        0.90,
                        OutlierScale::Identity,
                        &ExposureSpec::default(),
                    )
                    .unwrap()
                })
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_crossover_bioequivalence,
    bench_wild_bootstrap,
    bench_outlier_screening,
    bench_trajectory_mahalanobis
);
criterion_main!(benches);

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}
