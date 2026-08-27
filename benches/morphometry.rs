//! Benchmarks for Cohort Morphometry & Latent PK Shape Manifolds (TNO-Morph).
//!
//! Evaluates scaling and throughput of:
//! - Cohort shape dictionary fitting (Karcher mean + tangent fPCA) over cohort sizes N = 16, 64, 256.
//! - Optimal dynamic programming SRVF diffeomorphic time warping across grid resolutions K = 24, 48, 96.
//! - Whole-cohort profile projection, inter-sample peak inversion, and feature attribution.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use opnca_ml::morphometry::{
    evaluate_feature_attribution, find_optimal_warping, CohortShapeDictionary, ElasticCurve,
};

fn generate_synthetic_profile(
    tmax: f64,
    ke: f64,
    cmax: f64,
    k_points: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut times = Vec::with_capacity(k_points);
    let mut concs = Vec::with_capacity(k_points);
    for i in 0..k_points {
        let t = (i as f64) * (24.0 / (k_points - 1) as f64);
        let c = if t <= tmax {
            cmax * (t / tmax)
        } else {
            cmax * (-(ke * (t - tmax))).exp()
        };
        times.push(t);
        concs.push(c);
    }
    (times, concs)
}

fn bench_cohort_dictionary_fit(c: &mut Criterion) {
    let mut group = c.benchmark_group("cohort_dictionary_fit");

    for &n in &[16usize, 64, 256] {
        let mut cohort = Vec::with_capacity(n);
        for i in 0..n {
            let tmax = 1.0 + ((i % 10) as f64) * 0.2;
            let ke = 0.10 + ((i % 8) as f64) * 0.02;
            let cmax = 10.0 + ((i % 5) as f64) * 2.0;
            cohort.push(generate_synthetic_profile(tmax, ke, cmax, 16));
        }

        group.bench_function(BenchmarkId::new("fit_cohort_n", n), |b| {
            b.iter(|| CohortShapeDictionary::fit_from_cohort(&cohort, 32, 3).unwrap())
        });
    }

    group.finish();
}

fn bench_diffeomorphic_warping(c: &mut Criterion) {
    let mut group = c.benchmark_group("diffeomorphic_warping");

    let p1 = generate_synthetic_profile(1.5, 0.15, 12.0, 32);
    let p2 = generate_synthetic_profile(3.0, 0.12, 10.0, 32);

    let c1 = ElasticCurve::new(p1.0, p1.1);
    let c2 = ElasticCurve::new(p2.0, p2.1);

    for &k in &[24usize, 48, 96] {
        let q1 = c1.resample_uniform(k).to_srvf();
        let q2 = c2.resample_uniform(k).to_srvf();

        group.bench_function(BenchmarkId::new("srvf_dp_warping_k", k), |b| {
            b.iter(|| find_optimal_warping(&q1, &q2, k))
        });
    }

    group.finish();
}

fn bench_projection_and_attribution(c: &mut Criterion) {
    let mut group = c.benchmark_group("projection_and_attribution");

    let mut cohort = Vec::with_capacity(32);
    for i in 0..32 {
        let tmax = 1.2 + ((i % 6) as f64) * 0.2;
        let ke = 0.14;
        cohort.push(generate_synthetic_profile(tmax, ke, 15.0, 16));
    }
    let dict = CohortShapeDictionary::fit_from_cohort(&cohort, 32, 3).unwrap();
    let test_profile = generate_synthetic_profile(1.6, 0.14, 14.0, 16);

    group.bench_function("project_and_attribute_profile", |b| {
        b.iter(|| {
            let (proj, _) = dict.project_profile(&test_profile.0, &test_profile.1);
            evaluate_feature_attribution(&test_profile.0, &test_profile.1, &dict, &proj)
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_cohort_dictionary_fit,
    bench_diffeomorphic_warping,
    bench_projection_and_attribution
);
criterion_main!(benches);
