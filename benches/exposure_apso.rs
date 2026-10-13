//! Head-to-head benchmark (issue #12 follow-up): the default fused exposure
//! kernel (`TensorEngine::compute_exposure_metrics`) versus the APSO-reduced
//! alternative (`TensorEngine::compute_exposure_metrics_apso`) on identical
//! `BatchInput`s. Both conditions call `TensorEngine` methods directly on a
//! `realistic_batch`, like the other harnesses that feed the manuscript
//! (`auc.rs`, `terminal.rs`, etc.) — neither goes through
//! `gather_tensor_chunked`/`MemoryPolicy` at all, so this is not subject to
//! that memory-budget axis (see `benches/README.md`'s "Result-equivalence
//! discipline & Memory Benchmark Provenance" section). Same-result
//! equivalence is asserted before every timed group, matching the
//! established "assert equivalence, then time" pattern in `terminal.rs` and
//! `likelihood.rs`.
//!
//! A priori expectation, stated up front rather than assumed after the fact
//! (see `compute_exposure_metrics_apso`'s own doc comment): APSO's
//! segment-tree/streaming machinery amortizes construction cost against
//! *incremental* reuse that a one-shot whole-profile batch reduction doesn't
//! have, while the fused kernel is already a single flat `O(N*T)` pass — so
//! `apso` is more likely to be slower or comparable here. This must be
//! measured, not assumed; see `benches/README.md` for the actual numbers.

#[path = "common.rs"]
mod common;

use common::{exposure_diff_batches, realistic_batch, report_agreement, BENCH_SEED};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;
use opnca_types::BatchInput;

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn assert_equivalent(engine: &TensorEngine<NdarrayBackend>, batch: &BatchInput) {
    let policy = integration_policy();
    let fused = engine.compute_exposure_metrics(batch, &policy).unwrap();
    let apso = engine
        .compute_exposure_metrics_apso(batch, &policy)
        .unwrap();

    let nan_aware_eq = |a: f64, b: f64| {
        (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-8 * (1.0 + a.abs().max(b.abs()))
    };
    let (n, _) = batch.concentration.dim();
    for p in 0..n {
        assert!(
            nan_aware_eq(fused.cmax[[p, 0]], apso.cmax[[p, 0]]),
            "cmax at {p}"
        );
        assert!(
            nan_aware_eq(fused.tmax[[p, 0]], apso.tmax[[p, 0]]),
            "tmax at {p}"
        );
        assert!(
            nan_aware_eq(fused.cmin[[p, 0]], apso.cmin[[p, 0]]),
            "cmin at {p}"
        );
        assert!(
            nan_aware_eq(fused.tmin[[p, 0]], apso.tmin[[p, 0]]),
            "tmin at {p}"
        );
        assert!(
            nan_aware_eq(fused.clast[[p, 0]], apso.clast[[p, 0]]),
            "clast at {p}"
        );
        assert!(
            nan_aware_eq(fused.tlast[[p, 0]], apso.tlast[[p, 0]]),
            "tlast at {p}"
        );
        assert!(
            nan_aware_eq(fused.auc_last_linear[[p, 0]], apso.auc_last_linear[[p, 0]]),
            "auc_last_linear at {p}"
        );
        assert!(
            nan_aware_eq(
                fused.aumc_last_linear[[p, 0]],
                apso.aumc_last_linear[[p, 0]]
            ),
            "aumc_last_linear at {p}"
        );
        assert!(
            nan_aware_eq(fused.auc_last_hybrid[[p, 0]], apso.auc_last_hybrid[[p, 0]]),
            "auc_last_hybrid at {p}"
        );
        assert!(
            nan_aware_eq(
                fused.aumc_last_hybrid[[p, 0]],
                apso.aumc_last_hybrid[[p, 0]]
            ),
            "aumc_last_hybrid at {p}"
        );
    }
}

fn add_conditions(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    parameter: usize,
    batch: &BatchInput,
) {
    let engine = TensorEngine::new(NdarrayBackend);
    assert_equivalent(&engine, batch);
    let policy = integration_policy();
    {
        let fused = engine.compute_exposure_metrics(batch, &policy).unwrap();
        let apso = engine
            .compute_exposure_metrics_apso(batch, &policy)
            .unwrap();
        let (n, t) = batch.concentration.dim();
        report_agreement(
            "exposure_apso",
            n,
            t,
            "apso_vs_fused",
            exposure_diff_batches(&fused, &apso),
        );
    }

    group.bench_with_input(BenchmarkId::new("fused", parameter), batch, |b, batch| {
        b.iter(|| engine.compute_exposure_metrics(batch, &policy))
    });
    group.bench_with_input(BenchmarkId::new("apso", parameter), batch, |b, batch| {
        b.iter(|| engine.compute_exposure_metrics_apso(batch, &policy))
    });
}

fn bench_exposure_by_n(c: &mut Criterion) {
    let mut group = c.benchmark_group("exposure_apso_by_n_t24");
    for &n in &[8usize, 32, 128, 512, 2_048] {
        let batch = realistic_batch(n, 24, BENCH_SEED);
        add_conditions(&mut group, n, &batch);
    }
    group.finish();
}

fn bench_exposure_by_t(c: &mut Criterion) {
    let mut group = c.benchmark_group("exposure_apso_by_time_n64");
    for &t in &[12usize, 24, 48, 96] {
        let batch = realistic_batch(64, t, BENCH_SEED);
        add_conditions(&mut group, t, &batch);
    }
    group.finish();
}

criterion_group!(benches, bench_exposure_by_n, bench_exposure_by_t);
criterion_main!(benches);
