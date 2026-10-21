# opnca-ml-research

`opnca-ml-research` holds the Burn/Flex-based neural-reconstruction and
tensor-backend experiments that used to live inside `opnca-ml`, split out so the
production dependency graph — `opnca-cli`, the R bindings, and the default CI job —
never needs `burn` at all. Nothing in this crate is used by `opnca-cli`.

**Default build is a near-empty stub.** With no features enabled, every module here
is `#[cfg]`-gated out and the crate compiles (and tests) trivially with zero `burn`
dependency:

```bash
cargo build -p opnca-ml-research   # empty stub, no burn
cargo test -p opnca-ml-research    # no tests to run
```

Real coverage requires opting in:

```bash
cargo build -p opnca-ml-research --features training
cargo test -p opnca-ml-research --features training
```

| Feature | Adds |
|---|---|
| `burn-flex` | Burn inference, SafeTensors support, and latent adaptation. |
| `training` | Burn autodiff and training examples (implies `burn-flex`). |
| `flex-rayon` | Rayon support for the optional Flex backend. |
| `flex-nca-experiments` | Experimental Flex NCA kernels (the `flex_backend` benchmark). |

## Modules

| Module | Contents |
|---|---|
| `burn_model` | The latent attentive neural process reconstructor (`BurnFlexReconstructor`) and its training loop. |
| `empirical_ode_model` | The empirical (mechanism-free) one-state neural ODE reconstructor and adaptation/training code. |
| `pk_ode_model` | The mechanistic PK-ODE neural reconstructor, direct-fit diagnostic, and training code. |
| `pk_ode` | The shared differentiable RK4 PK-ODE solver used by `pk_ode_model`. |
| `flex_experiments` | A narrow issue-19 research harness comparing one Flex-backend kernel against plain ndarray. |

Each of the reconstructor modules implements the `ProfileReconstructor` trait defined
in `opnca-ml` (this crate depends back on `opnca-ml` for that trait and its non-neural
production types — `CleanCurveConfig`, `EndpointConditioningBatch`, `QueryGridPolicy`,
`MlError`, etc.).

Examples requiring `training`/`burn-flex` (`train_synthetic`, `train_pk_ode`,
`train_empirical_ode`, `diagnose_oral_ode`, `evaluate_theoph`, `evaluate_admiral`,
`benchmark_adaptation`, `assess_synthetic`, `evaluate_public_dataset`) declare that in
`Cargo.toml`:

```bash
cargo run -p opnca-ml-research --example train_synthetic --features training --release
cargo run -p opnca-ml-research --example evaluate_theoph --features burn-flex --release
```

## Why this is a separate, deliberately negative-result crate

Every model family here has already been evaluated and rejected for production use,
documented in detail in the root `CLAUDE.md`'s "Current stage" history (issues #16,
#18, #19) and in `validation/ml/`:

- The reconstruction candidates (V1 through the peak-aware neural ODE) were rejected
  across five-plus iterations: masked reconstruction endpoint MARE ran 25-68% versus
  0.8-1.6% for conventional observed-only NCA on the same folds, and several
  candidates' Theoph masked log-RMSE was worse than plain linear interpolation
  (0.214). None is recommended for use; several are explicitly
  `recommended_for_use = false` in their own output.
- The `flex_backend` benchmark (`--features flex-nca-experiments`) measured the Flex
  tensor backend as consistently **about 2.5-4.5x slower** than direct eager `ndarray` for
  an equivalent `f64` linear-AUC kernel across a range of batch sizes — a documented
  negative result, not a stepping stone to a future `TensorNcaBackend` implementation.

This crate exists to keep those experiments buildable and their negative results
reproducible, not because any of them are close to production adoption. If you're
looking for the parts of the former `opnca-ml` that *are* used in production, see
[`opnca-ml`](../opnca-ml/README.md) — C-QTc, dose-proportionality, metabolite/unbound,
cohort morphometry, and differentiable NCA all stayed there.
