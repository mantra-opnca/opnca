//! Benchmark for Associative Pharmacokinetic Summary Operators (APSO, issues #12 and #15).
//!
//! Evaluates:
//! 1. `streaming_ingestion`: $O(1)$ append per observation across increasing profile length $T$.
//! 2. `segment_tree_point_update`: $O(\log T)$ point update vs $O(T)$ scratch recompute across $T \in \{16, 64, 256, 1024\}$.
//! 3. `segmented_scan_multidose`: Single-pass associative segmented scan vs repeated occasion slicing.
//! 4. `tree_reduction`: Binary tree divide-and-conquer vs sequential fold.

#[path = "common.rs"]
mod common;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_backend_api::{ApsoExposureSummary, ApsoObservation, OrderedSummary};
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::{
    reduce_tree, segmented_scan_batch, NcaSegmentTree, StreamingNcaAccumulator,
};

fn sample_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn generate_observations(t_len: usize) -> Vec<ApsoObservation> {
    // One noisy oral-dose profile over 24 h, with missing and below-quantification
    // samples as unusable observations (the same generator as the other harnesses).
    let batch = common::realistic_batch(1, t_len, common::BENCH_SEED);
    let (usable, barrier) = common::usable_and_barrier(&batch);
    (0..t_len)
        .map(|j| {
            ApsoObservation::new(
                batch.actual_time[[0, j]],
                batch.concentration[[0, j]],
                usable[[0, j]],
                barrier[[0, j]],
            )
        })
        .collect()
}

fn bench_streaming(c: &mut Criterion) {
    let mut group = c.benchmark_group("streaming_ingestion");
    let policy = sample_policy();

    for &t_len in &[16usize, 64, 256, 1024] {
        let obs = generate_observations(t_len);

        group.bench_with_input(
            BenchmarkId::new("streaming_append_all", t_len),
            &obs,
            |b, obs| {
                b.iter(|| {
                    let mut stream = StreamingNcaAccumulator::new(policy);
                    for p in obs {
                        stream.append(*p);
                    }
                    black_box(stream.summary());
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("sequential_fold", t_len),
            &obs,
            |b, obs| {
                b.iter(|| {
                    let mut acc = ApsoExposureSummary::empty();
                    for p in obs {
                        let lifted = ApsoExposureSummary::lift(p);
                        acc = acc.merge_ordered(&lifted, &policy);
                    }
                    black_box(acc);
                })
            },
        );

        group.bench_with_input(BenchmarkId::new("tree_reduction", t_len), &obs, |b, obs| {
            b.iter(|| {
                black_box(reduce_tree(obs, &policy));
            })
        });
    }
    group.finish();
}

fn bench_segment_tree(c: &mut Criterion) {
    let mut group = c.benchmark_group("segment_tree_point_update");
    let policy = sample_policy();

    for &t_len in &[16usize, 64, 256, 1024] {
        let obs = generate_observations(t_len);
        let mut st = NcaSegmentTree::from_observations(&obs, policy);
        let mid_idx = t_len / 2;
        // The corrected observation: the middle sample, at its own time, with twice
        // its concentration, usable.
        let mutated_obs = ApsoObservation::new(
            obs[mid_idx].time,
            2.0 * obs[mid_idx].conc.max(0.1),
            true,
            false,
        );

        // Before timing, the updated tree must equal the summary rebuilt from all
        // observations.
        {
            let mut check_tree = NcaSegmentTree::from_observations(&obs, policy);
            check_tree.update(mid_idx, mutated_obs);
            let mut corrected = obs.clone();
            corrected[mid_idx] = mutated_obs;
            let rebuilt = reduce_tree(&corrected, &policy);
            let updated = check_tree.root_summary();
            let diff = [
                common::scaled_diff(updated.auc_linear, rebuilt.auc_linear),
                common::scaled_diff(updated.auc_hybrid, rebuilt.auc_hybrid),
                common::scaled_diff(updated.auc_log, rebuilt.auc_log),
                common::scaled_diff(updated.aumc_log, rebuilt.aumc_log),
                common::scaled_diff(updated.aumc_linear, rebuilt.aumc_linear),
                common::scaled_diff(updated.aumc_hybrid, rebuilt.aumc_hybrid),
                common::scaled_diff(updated.cmax, rebuilt.cmax),
                common::scaled_diff(updated.last_conc, rebuilt.last_conc),
            ]
            .into_iter()
            .fold(0.0, f64::max);
            common::report_agreement(
                "segment_tree_point_update",
                1,
                t_len,
                "update_vs_rebuild",
                diff,
            );
        }

        group.bench_with_input(
            BenchmarkId::new("segment_tree_update", t_len),
            &t_len,
            |b, _| {
                b.iter(|| {
                    st.update(mid_idx, mutated_obs);
                    black_box(st.root_summary());
                })
            },
        );

        group.bench_with_input(BenchmarkId::new("full_recompute", t_len), &obs, |b, obs| {
            let mut mutated = obs.clone();
            mutated[mid_idx] = mutated_obs;
            b.iter(|| {
                black_box(reduce_tree(&mutated, &policy));
            })
        });
    }
    group.finish();
}

fn bench_segmented_scan(c: &mut Criterion) {
    let mut group = c.benchmark_group("segmented_scan_multidose");
    let policy = sample_policy();
    let n_profiles = 64;
    let n_occasions = 4;
    let points_per_occasion = 12;
    let total_time = n_occasions * points_per_occasion;

    let mut time = Array2::<f64>::zeros((n_profiles, total_time));
    let mut conc = Array2::<f64>::zeros((n_profiles, total_time));
    let usable = Array2::<bool>::from_elem((n_profiles, total_time), true);
    let barrier = Array2::<bool>::from_elem((n_profiles, total_time), false);
    let mut occasion_starts = Array2::<bool>::from_elem((n_profiles, total_time), false);

    for p in 0..n_profiles {
        for occ in 0..n_occasions {
            let start_idx = occ * points_per_occasion;
            occasion_starts[[p, start_idx]] = true;
            for pt in 0..points_per_occasion {
                let idx = start_idx + pt;
                let t = (pt as f64) * 1.0;
                time[[p, idx]] = (occ as f64) * 12.0 + t;
                conc[[p, idx]] = 100.0 * (-0.15 * t).exp() + 2.0;
            }
        }
    }

    group.bench_function("segmented_scan_batch", |b| {
        b.iter(|| {
            black_box(segmented_scan_batch(
                &time,
                &conc,
                &usable,
                &barrier,
                &occasion_starts,
                &policy,
            ));
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_streaming,
    bench_segment_tree,
    bench_segmented_scan,
);
criterion_main!(benches);
