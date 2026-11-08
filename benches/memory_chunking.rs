//! Memory scaling and profile chunking benchmark (spec §10, §11.11, §15).
//!
//! Evaluates throughput and execution overhead across memory management modes:
//! 1. `unlimited`: monolithic unbounded whole-batch execution (historical default for previous benchmarks).
//! 2. `budget_512mb`: default 512 MB working memory budget.
//! 3. `budget_constrained`: memory-constrained 256 KB budget triggering automatic chunking on moderate batches.
//! 4. `chunk_size_256`: explicit 256-profile fixed chunk size.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather;
use opnca_io::input::RawColumns;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;

fn generate_synthetic_raw_columns(n_profiles: usize, n_times: usize) -> RawColumns {
    let mut ids = Vec::with_capacity(n_profiles * n_times);
    let mut actual_time = Vec::with_capacity(n_profiles * n_times);
    let mut concentration = Vec::with_capacity(n_profiles * n_times);
    let mut dose = Vec::with_capacity(n_profiles * n_times);
    let mut route = Vec::with_capacity(n_profiles * n_times);
    let mut blq = Vec::with_capacity(n_profiles * n_times);
    let mut missing = Vec::with_capacity(n_profiles * n_times);
    let mut excluded = Vec::with_capacity(n_profiles * n_times);

    for p in 0..n_profiles {
        let pid = format!("SUBJ_{:06}", p);
        let dose_val = 100.0;
        let k_el = 0.08 + (p % 50) as f64 * 0.001;
        let c0 = 100.0;

        for j in 0..n_times {
            let t = j as f64 * (24.0 / (n_times as f64 - 1.0).max(1.0));
            ids.push(pid.clone());
            actual_time.push(t);
            let conc = (c0 * (-k_el * t).exp()).max(0.0);
            concentration.push(conc);
            dose.push(dose_val);
            route.push("iv".to_string());
            blq.push(false);
            missing.push(false);
            excluded.push(false);
        }
    }

    RawColumns {
        ids,
        actual_time,
        nominal_time: None,
        concentration,
        dose,
        route,
        infusion_duration: None,
        lloq: Some(vec![0.05; n_profiles * n_times]),
        blq: Some(blq),
        missing: Some(missing),
        excluded: Some(excluded),
        interval: None,
    }
}

fn bench_memory_chunking(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_scaling_and_chunking");

    let metrics = vec![
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::AucLast,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::PctAucExtrapolated,
        MetricId::Cl,
        MetricId::Vz,
    ];

    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let engine = TensorEngine::new(NdarrayBackend);
    let t_points = 24;

    for &n_profiles in &[512, 2048, 8192] {
        let cols = generate_synthetic_raw_columns(n_profiles, t_points);

        // 1. Unlimited (monolithic)
        let mem_unlimited = MemoryPolicy::unlimited();
        group.bench_with_input(
            BenchmarkId::new("unlimited", format!("N={n_profiles}")),
            &cols,
            |b, input_cols| {
                b.iter(|| {
                    gather::gather_tensor_chunked(
                        &engine,
                        input_cols,
                        &Default::default(),
                        &metrics,
                        &integration,
                        &terminal,
                        &route,
                        &blq,
                        missingness,
                        &mem_unlimited,
                    )
                    .unwrap()
                })
            },
        );

        // 2. Budget 512 MB (default)
        let mem_512mb = MemoryPolicy::default();
        group.bench_with_input(
            BenchmarkId::new("budget_512mb", format!("N={n_profiles}")),
            &cols,
            |b, input_cols| {
                b.iter(|| {
                    gather::gather_tensor_chunked(
                        &engine,
                        input_cols,
                        &Default::default(),
                        &metrics,
                        &integration,
                        &terminal,
                        &route,
                        &blq,
                        missingness,
                        &mem_512mb,
                    )
                    .unwrap()
                })
            },
        );

        // 3. Constrained Budget (small budget triggering active chunking)
        let mem_constrained = MemoryPolicy::with_max_bytes(256 * 1024); // ~256 KB
        group.bench_with_input(
            BenchmarkId::new("budget_constrained", format!("N={n_profiles}")),
            &cols,
            |b, input_cols| {
                b.iter(|| {
                    gather::gather_tensor_chunked(
                        &engine,
                        input_cols,
                        &Default::default(),
                        &metrics,
                        &integration,
                        &terminal,
                        &route,
                        &blq,
                        missingness,
                        &mem_constrained,
                    )
                    .unwrap()
                })
            },
        );

        // 4. Explicit chunk size = 256
        let mem_chunk_256 = MemoryPolicy::with_chunk_size(256);
        group.bench_with_input(
            BenchmarkId::new("chunk_size_256", format!("N={n_profiles}")),
            &cols,
            |b, input_cols| {
                b.iter(|| {
                    gather::gather_tensor_chunked(
                        &engine,
                        input_cols,
                        &Default::default(),
                        &metrics,
                        &integration,
                        &terminal,
                        &route,
                        &blq,
                        missingness,
                        &mem_chunk_256,
                    )
                    .unwrap()
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_memory_chunking);
criterion_main!(benches);
