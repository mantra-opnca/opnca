//! Compute-bound kernel of the natural-gradient fit, with and without profiles in the SIMD lanes
//! (publication/scripts/tensor_win/PROTOCOL.md, experiment E2).
//!
//! `PkManifoldModel::evaluate_concentrations_and_jacobians` integrates an ODE with fixed-step RK4 (about
//! 1,000 steps to 24 h) and builds the Jacobian by central differences, which repeats the integration 2P
//! times. One natural-gradient step is that, the P x P information matrix, the gradient, and a damped
//! solve. Structures: first-order absorption, linear clearance, no recycling, so every profile shares the
//! step schedule (one-compartment P = 3, two-compartment P = 5).
//!
//! Arms (single thread):
//! - `a_model`: the existing code path, one profile at a time.
//! - `b_scalar`: a standalone kernel with one profile in the lane dimension (the lane kernel with L = 1).
//! - `b2_perturbations`: profile-wise; the 2P + 1 independent integrations of ONE profile are the lanes.
//! - `c4_profiles`, `c8_profiles`: the same kernel with 4 or 8 profiles in the lanes.
//! - `d_closed_form`: closed-form concentrations (one-compartment only): an algorithm effect, not a
//!   competitor for the formulation.
//!
//! The step of B, B2 and C is the same arithmetic per profile and is asserted equal before timing; the
//! step of A is asserted equal to it to 1e-6.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use opnca_ml::{
    compute_natural_gradient, AdministrationRoute, DispositionStructure, EhrStructure,
    EliminationStructure, ModelStructure, OralAbsorptionStructure, PkManifoldModel,
};

const DOSE: f64 = 100.0;
const K: usize = 11;
const TIMES: [f64; K] = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
const STEPS: usize = 2;
const MAXP: usize = 5;

struct Schedule {
    widths: Vec<f64>,
    /// Index of the sample recorded after each step (or `K` when none).
    sample_after: Vec<usize>,
}

/// The step schedule of `PkManifoldModel::evaluate_states` for a structure without event times.
fn schedule() -> Schedule {
    let max_time = TIMES[K - 1];
    let max_step = (max_time / 1024.0).clamp(0.0025, 0.125);
    let mut widths = Vec::new();
    let mut sample_after = Vec::new();
    let mut now = 0.0_f64;
    for (k, &target) in TIMES.iter().enumerate() {
        while now + 1e-12 < target {
            let next = (now + max_step).min(target);
            let width = next - now;
            if width <= 1e-14 {
                now = next;
                continue;
            }
            widths.push(width);
            sample_after.push(K);
            now = next;
        }
        *sample_after.last_mut().expect("at least one step") = k;
    }
    Schedule {
        widths,
        sample_after,
    }
}

#[derive(Clone, Copy)]
struct Structure {
    two: bool,
}

impl Structure {
    fn p(self) -> usize {
        if self.two {
            5
        } else {
            3
        }
    }
    /// Decoded (cl, v1, q2, v2, ka) from the parameter vector.
    fn decode(self, t: &[f64; MAXP]) -> [f64; 5] {
        if self.two {
            [t[0], t[1], t[2], t[3], t[4]]
        } else {
            [t[0], t[1], 0.0, 1.0, t[2]]
        }
    }
    fn truth(self) -> [f64; MAXP] {
        if self.two {
            [5.0, 20.0, 2.0, 30.0, 1.5]
        } else {
            [5.0, 20.0, 1.5, 1.0, 1.0]
        }
    }
    fn model_structure(self) -> ModelStructure {
        ModelStructure {
            route: AdministrationRoute::Oral,
            absorption: Some(OralAbsorptionStructure::FirstOrder),
            disposition: if self.two {
                DispositionStructure::TwoCompartment
            } else {
                DispositionStructure::OneCompartment
            },
            elimination: EliminationStructure::Linear,
            ehr: EhrStructure::None,
        }
    }
}

/// RK4 integration of the oral first-order model for L parameter sets at once. Concentrations at the
/// sampling times: `out[k][lane]`. The arithmetic per lane follows `PkManifoldModel` (derivative,
/// `add_scaled`, the RK4 combination, the clamp of tiny negative states).
#[inline(never)]
fn integrate_lanes<const L: usize>(
    two: bool,
    sched: &Schedule,
    cl: &[f64; L],
    v1: &[f64; L],
    q2: &[f64; L],
    v2: &[f64; L],
    ka: &[f64; L],
) -> [[f64; L]; K] {
    let mut x0 = [DOSE; L];
    let mut x6 = [0.0; L];
    let mut x7 = [0.0; L];
    let mut out = [[0.0; L]; K];

    #[inline(always)]
    fn deriv<const L: usize>(
        two: bool,
        x0: &[f64; L],
        x6: &[f64; L],
        x7: &[f64; L],
        cl: &[f64; L],
        v1: &[f64; L],
        q2: &[f64; L],
        v2: &[f64; L],
        ka: &[f64; L],
    ) -> ([f64; L], [f64; L], [f64; L]) {
        let mut d0 = [0.0; L];
        let mut d6 = [0.0; L];
        let mut d7 = [0.0; L];
        for l in 0..L {
            let flux = ka[l] * x0[l];
            d0[l] = 0.0 - flux;
            let input = 0.0 + flux;
            let c = x6[l] / v1[l];
            let elim = cl[l] * c;
            let pf = if two {
                q2[l] * (c - x7[l] / v2[l])
            } else {
                0.0
            };
            d6[l] = 0.0 + (input + 0.0 - elim - pf - 0.0);
            d7[l] = 0.0 + pf;
        }
        (d0, d6, d7)
    }

    for (i, &w) in sched.widths.iter().enumerate() {
        let (a0, a6, a7) = deriv(two, &x0, &x6, &x7, cl, v1, q2, v2, ka);
        let mut s0 = [0.0; L];
        let mut s6 = [0.0; L];
        let mut s7 = [0.0; L];
        for l in 0..L {
            s0[l] = x0[l] + a0[l] * (w * 0.5);
            s6[l] = x6[l] + a6[l] * (w * 0.5);
            s7[l] = x7[l] + a7[l] * (w * 0.5);
        }
        let (b0, b6, b7) = deriv(two, &s0, &s6, &s7, cl, v1, q2, v2, ka);
        for l in 0..L {
            s0[l] = x0[l] + b0[l] * (w * 0.5);
            s6[l] = x6[l] + b6[l] * (w * 0.5);
            s7[l] = x7[l] + b7[l] * (w * 0.5);
        }
        let (c0, c6, c7) = deriv(two, &s0, &s6, &s7, cl, v1, q2, v2, ka);
        for l in 0..L {
            s0[l] = x0[l] + c0[l] * w;
            s6[l] = x6[l] + c6[l] * w;
            s7[l] = x7[l] + c7[l] * w;
        }
        let (e0, e6, e7) = deriv(two, &s0, &s6, &s7, cl, v1, q2, v2, ka);
        for l in 0..L {
            let mut n0 = x0[l] + w * (a0[l] + 2.0 * b0[l] + 2.0 * c0[l] + e0[l]) / 6.0;
            let mut n6 = x6[l] + w * (a6[l] + 2.0 * b6[l] + 2.0 * c6[l] + e6[l]) / 6.0;
            let mut n7 = x7[l] + w * (a7[l] + 2.0 * b7[l] + 2.0 * c7[l] + e7[l]) / 6.0;
            let tiny = 1e-8 * DOSE;
            if n0 < 0.0 && n0 > -tiny {
                n0 = 0.0;
            }
            if n6 < 0.0 && n6 > -tiny {
                n6 = 0.0;
            }
            if n7 < 0.0 && n7 > -tiny {
                n7 = 0.0;
            }
            x0[l] = n0;
            x6[l] = n6;
            x7[l] = n7;
        }
        let k = sched.sample_after[i];
        if k < K {
            for l in 0..L {
                out[k][l] = x6[l] / v1[l];
            }
        }
    }
    out
}

/// Central-difference parameter sets of one profile: nominal, P upper, P lower.
fn perturbed(st: Structure, theta: &[f64; MAXP]) -> (Vec<[f64; MAXP]>, Vec<f64>) {
    let p = st.p();
    let mut sets = vec![*theta];
    let mut denom = Vec::with_capacity(p);
    let mut uppers = Vec::new();
    let mut lowers = Vec::new();
    for i in 0..p {
        let v = theta[i];
        let width = (v.abs() * 1e-5).max(1e-6);
        let upper = v + width;
        let mut lower = v - width;
        if lower <= 0.0 {
            lower = v * 0.5;
        }
        denom.push(upper - lower);
        let mut u = *theta;
        u[i] = upper;
        let mut l = *theta;
        l[i] = lower;
        uppers.push(u);
        lowers.push(l);
    }
    sets.extend(uppers);
    sets.extend(lowers);
    (sets, denom)
}

/// Information matrix and gradient in log coordinates from predictions and the Jacobian
/// (proportional-error weighted least squares: variance (0.1 * prediction)^2).
fn assemble(
    p: usize,
    pred: &[f64; K],
    jac: &[[f64; MAXP]; K],
    y: &[f64; K],
    theta: &[f64; MAXP],
) -> ([[f64; MAXP]; MAXP], [f64; MAXP]) {
    let mut fim = [[0.0; MAXP]; MAXP];
    let mut g = [0.0; MAXP];
    for k in 0..K {
        let var = (0.1 * pred[k]) * (0.1 * pred[k]);
        let info = 1.0 / var;
        let score = -(y[k] - pred[k]) / var;
        let mut jc = [0.0; MAXP];
        for a in 0..p {
            jc[a] = jac[k][a] * theta[a];
        }
        for a in 0..p {
            g[a] += score * jc[a];
            for b in 0..p {
                fim[a][b] += info * jc[a] * jc[b];
            }
        }
    }
    for a in 0..p {
        fim[a][a] += 1e-3 * fim[a][a];
    }
    (fim, g)
}

fn cholesky_solve(p: usize, a: &[[f64; MAXP]; MAXP], g: &[f64; MAXP]) -> [f64; MAXP] {
    let mut l = [[0.0; MAXP]; MAXP];
    for i in 0..p {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            l[i][j] = if i == j { s.sqrt() } else { s / l[j][j] };
        }
    }
    let mut z = [0.0; MAXP];
    for i in 0..p {
        let mut s = g[i];
        for k in 0..i {
            s -= l[i][k] * z[k];
        }
        z[i] = s / l[i][i];
    }
    let mut x = [0.0; MAXP];
    for i in (0..p).rev() {
        let mut s = z[i];
        for k in i + 1..p {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

fn apply_step(p: usize, theta: &mut [f64; MAXP], step: &[f64; MAXP]) {
    for i in 0..p {
        theta[i] *= (-step[i].clamp(-0.3, 0.3)).exp();
    }
}

fn jacobian_from_sets(
    p: usize,
    conc: &dyn Fn(usize, usize) -> f64,
    denom: &[f64],
) -> ([f64; K], [[f64; MAXP]; K]) {
    let mut pred = [0.0; K];
    let mut jac = [[0.0; MAXP]; K];
    for k in 0..K {
        pred[k] = conc(0, k);
        for i in 0..p {
            jac[k][i] = (conc(1 + i, k) - conc(1 + p + i, k)) / denom[i];
        }
    }
    (pred, jac)
}

struct Problem {
    st: Structure,
    start: Vec<[f64; MAXP]>,
    y: Vec<[f64; K]>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.next().max(1e-12), self.next());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn problem(st: Structure, n: usize, sched: &Schedule) -> Problem {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let p = st.p();
    let mut start = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut truth = st.truth();
        let mut s = st.truth();
        for i in 0..p {
            truth[i] *= (0.2 * rng.normal()).exp();
            s[i] = truth[i] * (0.1 * rng.normal()).exp();
        }
        let d = st.decode(&truth);
        let c = integrate_lanes::<1>(st.two, sched, &[d[0]], &[d[1]], &[d[2]], &[d[3]], &[d[4]]);
        let mut obs = [0.0; K];
        for k in 0..K {
            obs[k] = c[k][0] * (1.0 + 0.1 * rng.normal());
        }
        start.push(s);
        y.push(obs);
    }
    Problem { st, start, y }
}

fn run_a(pr: &Problem, n: usize) -> Vec<[f64; MAXP]> {
    let p = pr.st.p();
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let mut theta = pr.start[idx];
        for _ in 0..STEPS {
            let model =
                PkManifoldModel::new(pr.st.model_structure(), DOSE, None, theta[..p].to_vec())
                    .unwrap();
            let (pred_v, jac_a) = model.evaluate_concentrations_and_jacobians(&TIMES).unwrap();
            let mut pred = [0.0; K];
            let mut jac = [[0.0; MAXP]; K];
            for k in 0..K {
                pred[k] = pred_v[k];
                for i in 0..p {
                    jac[k][i] = jac_a[[k, i]];
                }
            }
            let (fim, g) = assemble(p, &pred, &jac, &pr.y[idx], &theta);
            let fim_a = Array2::from_shape_fn((p, p), |(a, b)| fim[a][b]);
            let step_v = compute_natural_gradient(&fim_a, &g[..p]).unwrap();
            let mut step = [0.0; MAXP];
            step[..p].copy_from_slice(&step_v);
            apply_step(p, &mut theta, &step);
        }
        out.push(theta);
    }
    out
}

fn lanes_for_sets<const L: usize>(
    st: Structure,
    sets: &[[f64; MAXP]],
) -> ([f64; L], [f64; L], [f64; L], [f64; L], [f64; L]) {
    let mut cl = [1.0; L];
    let mut v1 = [1.0; L];
    let mut q2 = [0.0; L];
    let mut v2 = [1.0; L];
    let mut ka = [1.0; L];
    for l in 0..L {
        let d = st.decode(&sets[l.min(sets.len() - 1)]);
        cl[l] = d[0];
        v1[l] = d[1];
        q2[l] = d[2];
        v2[l] = d[3];
        ka[l] = d[4];
    }
    (cl, v1, q2, v2, ka)
}

/// B: one profile at a time, each integration with one lane.
fn run_b(pr: &Problem, sched: &Schedule, n: usize) -> Vec<[f64; MAXP]> {
    let st = pr.st;
    let p = st.p();
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let mut theta = pr.start[idx];
        for _ in 0..STEPS {
            let (sets, denom) = perturbed(st, &theta);
            let concs: Vec<[[f64; 1]; K]> = sets
                .iter()
                .map(|s| {
                    let (cl, v1, q2, v2, ka) = lanes_for_sets::<1>(st, std::slice::from_ref(s));
                    integrate_lanes::<1>(st.two, sched, &cl, &v1, &q2, &v2, &ka)
                })
                .collect();
            let (pred, jac) = jacobian_from_sets(p, &|s, k| concs[s][k][0], &denom);
            let (fim, g) = assemble(p, &pred, &jac, &pr.y[idx], &theta);
            let step = cholesky_solve(p, &fim, &g);
            apply_step(p, &mut theta, &step);
        }
        out.push(theta);
    }
    out
}

/// B2: one profile at a time; its 2P + 1 integrations are the lanes (L = 8 or 12).
fn run_b2<const L: usize>(pr: &Problem, sched: &Schedule, n: usize) -> Vec<[f64; MAXP]> {
    let st = pr.st;
    let p = st.p();
    assert!(2 * p < L);
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let mut theta = pr.start[idx];
        for _ in 0..STEPS {
            let (sets, denom) = perturbed(st, &theta);
            let (cl, v1, q2, v2, ka) = lanes_for_sets::<L>(st, &sets);
            let conc = integrate_lanes::<L>(st.two, sched, &cl, &v1, &q2, &v2, &ka);
            let (pred, jac) = jacobian_from_sets(p, &|s, k| conc[k][s], &denom);
            let (fim, g) = assemble(p, &pred, &jac, &pr.y[idx], &theta);
            let step = cholesky_solve(p, &fim, &g);
            apply_step(p, &mut theta, &step);
        }
        out.push(theta);
    }
    out
}

/// C: L profiles in the lanes; each of the 2P + 1 parameter sets is integrated for the whole group.
fn run_c<const L: usize>(pr: &Problem, sched: &Schedule, n: usize) -> Vec<[f64; MAXP]> {
    let st = pr.st;
    let p = st.p();
    assert_eq!(n % L, 0);
    let mut out = Vec::with_capacity(n);
    for g0 in (0..n).step_by(L) {
        let mut thetas: Vec<[f64; MAXP]> = pr.start[g0..g0 + L].to_vec();
        for _ in 0..STEPS {
            let per: Vec<(Vec<[f64; MAXP]>, Vec<f64>)> =
                thetas.iter().map(|t| perturbed(st, t)).collect();
            let mut concs: Vec<[[f64; L]; K]> = Vec::with_capacity(2 * p + 1);
            for s in 0..2 * p + 1 {
                let sets: Vec<[f64; MAXP]> = per.iter().map(|(sets, _)| sets[s]).collect();
                let (cl, v1, q2, v2, ka) = lanes_for_sets::<L>(st, &sets);
                concs.push(integrate_lanes::<L>(st.two, sched, &cl, &v1, &q2, &v2, &ka));
            }
            for l in 0..L {
                let (pred, jac) = jacobian_from_sets(p, &|s, k| concs[s][k][l], &per[l].1);
                let (fim, g) = assemble(p, &pred, &jac, &pr.y[g0 + l], &thetas[l]);
                let step = cholesky_solve(p, &fim, &g);
                apply_step(p, &mut thetas[l], &step);
            }
        }
        out.extend(thetas);
    }
    out
}

/// D: closed-form one-compartment concentrations with the same central-difference Jacobian.
fn closed_form(theta: &[f64; MAXP]) -> [f64; K] {
    let (cl, v, ka) = (theta[0], theta[1], theta[2]);
    let ke = cl / v;
    let mut c = [0.0; K];
    for k in 0..K {
        c[k] = DOSE * ka / (v * (ka - ke)) * ((-ke * TIMES[k]).exp() - (-ka * TIMES[k]).exp());
    }
    c
}

fn run_d(pr: &Problem, n: usize) -> Vec<[f64; MAXP]> {
    let st = pr.st;
    let p = st.p();
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let mut theta = pr.start[idx];
        for _ in 0..STEPS {
            let (sets, denom) = perturbed(st, &theta);
            let concs: Vec<[f64; K]> = sets.iter().map(closed_form).collect();
            let (pred, jac) = jacobian_from_sets(p, &|s, k| concs[s][k], &denom);
            let (fim, g) = assemble(p, &pred, &jac, &pr.y[idx], &theta);
            let step = cholesky_solve(p, &fim, &g);
            apply_step(p, &mut theta, &step);
        }
        out.push(theta);
    }
    out
}

fn max_rel(a: &[[f64; MAXP]], b: &[[f64; MAXP]], p: usize) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| (0..p).map(move |i| (x[i] - y[i]).abs() / y[i].abs().max(1e-12)))
        .fold(0.0, f64::max)
}

fn check_agreement(st: Structure, sched: &Schedule) {
    let n = 64;
    let pr = problem(st, n, sched);
    let p = st.p();
    let b = run_b(&pr, sched, n);
    let b2 = if st.two {
        run_b2::<12>(&pr, sched, n)
    } else {
        run_b2::<8>(&pr, sched, n)
    };
    let c4 = run_c::<4>(&pr, sched, n);
    let c8 = run_c::<8>(&pr, sched, n);
    for (name, other) in [("b2", &b2), ("c4", &c4), ("c8", &c8)] {
        let diff = max_rel(other, &b, p);
        assert!(
            diff <= 1e-12,
            "{name} differs from the scalar kernel by {diff}"
        );
    }
    let a = run_a(&pr, n);
    let diff = max_rel(&a, &b, p);
    assert!(
        diff <= 1e-6,
        "model path differs from the scalar kernel by {diff}"
    );
    if !st.two {
        let d = run_d(&pr, n);
        let diff = max_rel(&d, &b, p);
        assert!(
            diff <= 1e-3,
            "closed form differs from the scalar kernel by {diff}"
        );
    }
}

fn bench_fim_kernel(c: &mut Criterion) {
    let sched = schedule();
    for (label, st) in [
        ("one_compartment", Structure { two: false }),
        ("two_compartment", Structure { two: true }),
    ] {
        check_agreement(st, &sched);
        let mut group = c.benchmark_group(format!("fim_kernel/{label}"));
        group
            .sample_size(10)
            .warm_up_time(Duration::from_secs(1))
            .measurement_time(Duration::from_secs(5));
        for &n in &[64usize, 1024, 4096] {
            let pr = problem(st, n, &sched);
            if n <= 1024 {
                group.bench_function(BenchmarkId::new("a_model", n), |b| b.iter(|| run_a(&pr, n)));
            }
            group.bench_function(BenchmarkId::new("b_scalar", n), |b| {
                b.iter(|| run_b(&pr, &sched, n))
            });
            if st.two {
                group.bench_function(BenchmarkId::new("b2_perturbations", n), |b| {
                    b.iter(|| run_b2::<12>(&pr, &sched, n))
                });
            } else {
                group.bench_function(BenchmarkId::new("b2_perturbations", n), |b| {
                    b.iter(|| run_b2::<8>(&pr, &sched, n))
                });
                group.bench_function(BenchmarkId::new("d_closed_form", n), |b| {
                    b.iter(|| run_d(&pr, n))
                });
            }
            group.bench_function(BenchmarkId::new("c4_profiles", n), |b| {
                b.iter(|| run_c::<4>(&pr, &sched, n))
            });
            group.bench_function(BenchmarkId::new("c8_profiles", n), |b| {
                b.iter(|| run_c::<8>(&pr, &sched, n))
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_fim_kernel);
criterion_main!(benches);
