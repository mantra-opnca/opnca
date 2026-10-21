//! Cross-subject layout and SIMD evaluation benchmark (spec §3.4, issues #14 & #15).
//!
//! Evaluates the exposure kernel (extrema, last observation, and the linear, linear-up/log-down
//! and log-down AUC/AUMC) on three layouts, with the same work in every condition:
//! 1. `profile_major:exposure_only`: standard row-major `[N, T]` layout where time is unit-stride.
//! 2. `time_major:exposure_only`: transposed `[T, N]` layout where subjects are contiguous at each time step.
//! 3. `time_major:exposure_with_conversion`: layout conversion `[N, T] -> [T, N]` plus the time-major kernel.
//! 4. `blocked_aosoa:exposure_only`: `[N/8, T, 8]` AoSoA layout with 8-subject lane width.
//! 5. `blocked_aosoa:exposure_with_conversion`: layout packing `[N, T] -> AoSoA` plus the blocked kernel.
//!
//! The profile-major and time-major layouts also have a terminal-slope candidate-selection kernel
//! (there is none for the blocked layout), timed together with the exposure kernel as
//! `profile_major:exposure_terminal`, `time_major:exposure_terminal` and
//! `time_major:exposure_terminal_with_conversion`. Compare the blocked layout only with the
//! `exposure_only` conditions (issue #64).

#[path = "common.rs"]
mod common;

use common::{max_array_diff, realistic_batch, report_agreement, usable_and_barrier, BENCH_SEED};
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

/// Largest scaled difference over the twelve exposure quantities of two kernel results.
fn exposure_set_diff(
    a: &opnca_backend_api::ExposureMetricsTensorSet<NdarrayBackend>,
    b: &opnca_backend_api::ExposureMetricsTensorSet<NdarrayBackend>,
) -> f64 {
    [
        max_array_diff(&a.cmax, &b.cmax),
        max_array_diff(&a.tmax, &b.tmax),
        max_array_diff(&a.cmin, &b.cmin),
        max_array_diff(&a.tmin, &b.tmin),
        max_array_diff(&a.clast, &b.clast),
        max_array_diff(&a.tlast, &b.tlast),
        max_array_diff(&a.auc_last_linear, &b.auc_last_linear),
        max_array_diff(&a.aumc_last_linear, &b.aumc_last_linear),
        max_array_diff(&a.auc_last_hybrid, &b.auc_last_hybrid),
        max_array_diff(&a.aumc_last_hybrid, &b.aumc_last_hybrid),
        max_array_diff(&a.auc_last_log, &b.auc_last_log),
        max_array_diff(&a.aumc_last_log, &b.aumc_last_log),
    ]
    .into_iter()
    .fold(0.0, f64::max)
}

/// Selected windows must be identical and the regression state equal.
fn terminal_set_diff(
    a: &opnca_backend_api::TerminalSelectionTensorSet<NdarrayBackend>,
    b: &opnca_backend_api::TerminalSelectionTensorSet<NdarrayBackend>,
) -> f64 {
    if a.start_index != b.start_index {
        return f64::INFINITY;
    }
    [
        max_array_diff(&a.anchor, &b.anchor),
        max_array_diff(&a.n, &b.n),
        max_array_diff(&a.mean_t, &b.mean_t),
        max_array_diff(&a.mean_y, &b.mean_y),
        max_array_diff(&a.m_tt, &b.m_tt),
        max_array_diff(&a.m_ty, &b.m_ty),
        max_array_diff(&a.m_yy, &b.m_yy),
    ]
    .into_iter()
    .fold(0.0, f64::max)
}

fn add_layout_conditions(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    parameter: usize,
    batch: &opnca_types::BatchInput,
) {
    let backend = NdarrayBackend;
    let policy = terminal_policy();

    // The masks the engines derive from the batch: missing and below-quantification
    // samples are not usable, and only positive usable concentrations enter the
    // terminal regression.
    let (usable, barrier) = usable_and_barrier(batch);
    let eligible = Array2::from_shape_fn(batch.actual_time.dim(), |ix| {
        usable[ix] && batch.concentration[ix] > 0.0
    });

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

    // Before timing, every layout must reproduce the standard kernel.
    {
        let (n, t) = batch.concentration.dim();
        let standard = backend
            .exposure_metrics(
                &batch.actual_time,
                &batch.concentration,
                &usable,
                &barrier,
                AumcLinearRule::default(),
            )
            .unwrap();
        let time_major = exposure_metrics_time_major(
            &time_tm,
            &conc_tm,
            &usable_tm,
            &barrier_tm,
            AumcLinearRule::default(),
        )
        .unwrap();
        let blocked = exposure_metrics_blocked_aosoa::<8>(
            &time_b,
            &conc_b,
            &usable_b,
            &barrier_b,
            orig_n,
            AumcLinearRule::default(),
        )
        .unwrap();
        report_agreement(
            "layout",
            n,
            t,
            "time_major_vs_standard",
            exposure_set_diff(&time_major, &standard),
        );
        report_agreement(
            "layout",
            n,
            t,
            "blocked_vs_standard",
            exposure_set_diff(&blocked, &standard),
        );
        let term_standard = backend
            .select_terminal_candidate(
                &batch.actual_time,
                &batch.concentration,
                &eligible,
                &standard.auc_last_hybrid,
                &standard.clast,
                &standard.tlast,
                &policy,
            )
            .unwrap();
        let term_time_major = select_terminal_candidate_time_major(
            &time_tm,
            &conc_tm,
            &eligible_tm,
            &time_major.auc_last_hybrid,
            &time_major.clast,
            &time_major.tlast,
            &policy,
        )
        .unwrap();
        report_agreement(
            "layout",
            n,
            t,
            "terminal_time_major_vs_standard",
            terminal_set_diff(&term_time_major, &term_standard),
        );
    }

    // Profile-Major, exposure and terminal kernels
    group.bench_with_input(
        BenchmarkId::new("profile_major:exposure_terminal", parameter),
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

    // Profile-Major, exposure kernel only (the same work as the blocked kernel below)
    group.bench_with_input(
        BenchmarkId::new("profile_major:exposure_only", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                backend
                    .exposure_metrics(
                        &batch.actual_time,
                        &batch.concentration,
                        &usable,
                        &barrier,
                        AumcLinearRule::default(),
                    )
                    .unwrap()
            })
        },
    );

    // Time-Major, exposure kernel only
    group.bench_with_input(
        BenchmarkId::new("time_major:exposure_only", parameter),
        batch,
        |b, _| {
            b.iter(|| {
                exposure_metrics_time_major(
                    &time_tm,
                    &conc_tm,
                    &usable_tm,
                    &barrier_tm,
                    AumcLinearRule::default(),
                )
                .unwrap()
            })
        },
    );

    // Time-Major, exposure kernel only, with the layout conversion
    group.bench_with_input(
        BenchmarkId::new("time_major:exposure_with_conversion", parameter),
        batch,
        |b, batch| {
            b.iter(|| {
                let t_tm = to_time_major(&batch.actual_time);
                let c_tm = to_time_major(&batch.concentration);
                let u_tm = to_time_major_bool(&usable);
                let b_tm = to_time_major_bool(&barrier);
                exposure_metrics_time_major(&t_tm, &c_tm, &u_tm, &b_tm, AumcLinearRule::default())
                    .unwrap()
            })
        },
    );

    // Time-Major, exposure and terminal kernels
    group.bench_with_input(
        BenchmarkId::new("time_major:exposure_terminal", parameter),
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

    // Time-Major, exposure and terminal kernels, with the layout conversion
    group.bench_with_input(
        BenchmarkId::new("time_major:exposure_terminal_with_conversion", parameter),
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

    // Blocked AoSoA, exposure kernel only
    group.bench_with_input(
        BenchmarkId::new("blocked_aosoa:exposure_only", parameter),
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

    // Blocked AoSoA, exposure kernel only, with the layout packing
    group.bench_with_input(
        BenchmarkId::new("blocked_aosoa:exposure_with_conversion", parameter),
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
        let batch = realistic_batch(n_profiles, 24, BENCH_SEED);
        add_layout_conditions(&mut by_profiles, n_profiles, &batch);
    }
    by_profiles.finish();

    let mut by_time = c.benchmark_group("layout_by_time_n128");
    for &n_time in &[12usize, 24, 48, 96] {
        let batch = realistic_batch(128, n_time, BENCH_SEED);
        add_layout_conditions(&mut by_time, n_time, &batch);
    }
    by_time.finish();
}

criterion_group!(benches, bench_layout);
criterion_main!(benches);
