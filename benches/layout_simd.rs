//! Cross-subject layout and SIMD evaluation benchmark (spec §3.4, issues #14 & #15).
//!
//! Evaluates:
//! 1. `profile_major:kernel_only`: standard row-major `[N, T]` layout where time is unit-stride.
//! 2. `time_major:kernel_only`: transposed column-major `[T, N]` layout where subjects are contiguous at each time step.
//! 3. `time_major:with_conversion`: layout conversion `[N, T] -> [T, N]` plus time-major kernel execution.
//! 4. `blocked_aosoa:kernel_only`: `[N/8, T, 8]` AoSoA layout with 8-subject lane width.
//! 5. `blocked_aosoa:with_conversion`: layout packing `[N, T] -> AoSoA` plus blocked kernel execution.

#[path = "common.rs"]
mod common;

use common::synthetic_batch;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_backend_ndarray::layout::{
    exposure_metrics_blocked_aosoa, exposure_metrics_time_major,
    select_terminal_candidate_time_major, to_blocked_aosoa, to_blocked_aosoa_bool, to_time_major,
    to_time_major_bool,
};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{AumcLinearRule, CompatibilityMode, TerminalEstimator, TerminalSelectionPolicy};

fn terminal_policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

fn add_layout_conditions(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    parameter: usize,
    batch: &opnca_types::BatchInput,
) {
    let backend = NdarrayBackend;
    let policy = terminal_policy();

    let usable = Array2::from_elem(batch.actual_time.dim(), true);
    let barrier = Array2::from_elem(batch.actual_time.dim(), false);
    let eligible = Array2::from_elem(batch.actual_time.dim(), true);

    // Pre-convert layouts for kernel-only measurements
    let time_tm = to_time_major(&batch.actual_time);
    let conc_tm = to_time_major(&batch.concentration);
    let usable_tm = to_time_major_bool(&usable);
    let barrier_tm = to_time_major_bool(&barrier);
    let eligible_tm = to_time_major_bool(&eligible);

    let (time_b, orig_n) = to_blocked_aosoa::<8>(&batch.actual_time);
    let (conc_b, _) = to_blocked_aosoa::<8>(&batch.concentration);
    let (usable_b, _) = to_blocked_aosoa_bool::<8>(&usable);
    let (barrier_b, _) = to_blocked_aosoa_bool::<8>(&barrier);

    // 1. Profile-Major (Kernel Only)
    group.bench_with_input(
        BenchmarkId::new("profile_major:kernel_only", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                let exp = backend
                    .exposure_metrics(
                        &batch.actual_time,
                        &batch.concentration,
                        &usable,
                        &barrier,
                        AumcLinearRule::default(),
                    )
                    .unwrap();
                let term = backend
                    .select_terminal_candidate(
                        &batch.actual_time,
                        &batch.concentration,
                        &eligible,
                        &exp.auc_last_hybrid,
                        &exp.clast,
                        &exp.tlast,
                        &policy,
                    )
                    .unwrap();
                (exp, term)
            })
        },
    );

    // 2. Time-Major (Kernel Only)
    group.bench_with_input(
        BenchmarkId::new("time_major:kernel_only", parameter),
        batch,
        |b, _| {
            b.iter(|| {
                let exp = exposure_metrics_time_major(
                    &time_tm,
                    &conc_tm,
                    &usable_tm,
                    &barrier_tm,
                    AumcLinearRule::default(),
                )
                .unwrap();
                let term = select_terminal_candidate_time_major(
                    &time_tm,
                    &conc_tm,
                    &eligible_tm,
                    &exp.auc_last_hybrid,
                    &exp.clast,
                    &exp.tlast,
                    &policy,
                )
                .unwrap();
                (exp, term)
            })
        },
    );

    // 3. Time-Major (With Layout Conversion)
    group.bench_with_input(
        BenchmarkId::new("time_major:with_conversion", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                let t_tm = to_time_major(&batch.actual_time);
                let c_tm = to_time_major(&batch.concentration);
                let u_tm = to_time_major_bool(&usable);
                let b_tm = to_time_major_bool(&barrier);
                let e_tm = to_time_major_bool(&eligible);

                let exp = exposure_metrics_time_major(
                    &t_tm,
                    &c_tm,
                    &u_tm,
                    &b_tm,
                    AumcLinearRule::default(),
                )
                .unwrap();
                let term = select_terminal_candidate_time_major(
                    &t_tm,
                    &c_tm,
                    &e_tm,
                    &exp.auc_last_hybrid,
                    &exp.clast,
                    &exp.tlast,
                    &policy,
                )
                .unwrap();
                (exp, term)
            })
        },
    );

    // 4. Blocked AoSoA (Kernel Only)
    group.bench_with_input(
        BenchmarkId::new("blocked_aosoa:kernel_only", parameter),
        batch,
        |b, _| {
            b.iter(|| {
                exposure_metrics_blocked_aosoa::<8>(
                    &time_b,
                    &conc_b,
                    &usable_b,
                    &barrier_b,
                    orig_n,
                    AumcLinearRule::default(),
                )
                .unwrap()
            })
        },
    );

    // 5. Blocked AoSoA (With Conversion)
    group.bench_with_input(
        BenchmarkId::new("blocked_aosoa:with_conversion", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                let (tb, on) = to_blocked_aosoa::<8>(&batch.actual_time);
                let (cb, _) = to_blocked_aosoa::<8>(&batch.concentration);
                let (ub, _) = to_blocked_aosoa_bool::<8>(&usable);
                let (bb, _) = to_blocked_aosoa_bool::<8>(&barrier);
                exposure_metrics_blocked_aosoa::<8>(
                    &tb,
                    &cb,
                    &ub,
                    &bb,
                    on,
                    AumcLinearRule::default(),
                )
                .unwrap()
            })
        },
    );
}

fn bench_layout(c: &mut Criterion) {
    let mut by_profiles = c.benchmark_group("layout_by_profiles_t24");
    for &n_profiles in &[8usize, 32, 128, 512, 2048] {
        let batch = synthetic_batch(n_profiles, 24);
        add_layout_conditions(&mut by_profiles, n_profiles, &batch);
    }
    by_profiles.finish();

    let mut by_time = c.benchmark_group("layout_by_time_n128");
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = synthetic_batch(128, n_time);
        add_layout_conditions(&mut by_time, n_time, &batch);
    }
    by_time.finish();
}

criterion_group!(benches, bench_layout);
criterion_main!(benches);
