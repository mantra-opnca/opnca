#!/usr/bin/env python3
"""Independent, from-scratch re-implementation (via scipy.optimize, not by reading
opnca-ml's Rust source) of the AUC-only sampling-design objective
opnca_ml::optimization::design::evaluate_design_loss_and_gradient implements
(crates/opnca-ml/src/optimization/design.rs), as a secondary numerical cross-check
that opnca's Adam-based analytical-gradient optimizer reaches a comparably low loss
to an independent general-purpose solver on the same explicit objective.

This is NOT a comparison against a named external optimal-sampling-design package
(PFIM, PopED) -- no such package is installed or trivial to add in this environment.
It checks convergence-QUALITY parity between two different optimizers on the same
closed-form objective, not agreement with established optimal-design theory. See
this directory's README.md and docs/guide/17_optimal_sampling_design.md for that
distinction and for the literature (D'Argenio & Katz 1983; Hughes et al. 2019) this
comparator does not reproduce or benchmark against.

The 1-compartment oral (Bateman) concentration formula, trapezoidal AUC, and
spacing-penalty objective are re-derived directly from the pharmacokinetic math, not
copied from the Rust implementation. Endpoints are held fixed at min_time/max_time
(matching the Rust optimizer's own endpoint-pinning behavior); only interior sample
times are free variables, exactly mirroring what the Rust Adam loop actually
optimizes over.
"""

import json
import sys

import numpy as np
from scipy.optimize import minimize

# Fixed scenario matching the Rust unit test fixture
# (gradient_design_optimizer_reduces_loss_and_matches_fd_direction,
# crates/opnca-ml/src/optimization/design.rs).
DOSE = 100.0
CLEARANCE = 5.0
VOLUME = 20.0
KA = 1.5
BIOAVAILABILITY = 1.0
TRUE_AUC = 20.0

MIN_TIME = 0.0
MAX_TIME = 24.0
SPACING_PENALTY_WEIGHT = 0.01

INITIAL_TIMES = [0.0, 1.0, 5.0, 10.0, 24.0]


def concentration(t):
    """1-compartment oral (Bateman) concentration, re-derived from the standard
    pharmacokinetic closed form -- not copied from the Rust implementation."""
    if t <= 0.0:
        return 0.0
    ke = CLEARANCE / VOLUME
    amp = DOSE * BIOAVAILABILITY * KA / (VOLUME * (KA - ke))
    return amp * (np.exp(-ke * t) - np.exp(-KA * t))


def trapezoidal_auc(times):
    auc = 0.0
    for i in range(len(times) - 1):
        dt = times[i + 1] - times[i]
        if dt > 0.0:
            auc += 0.5 * dt * (concentration(times[i]) + concentration(times[i + 1]))
    return auc


def spacing_penalty(times):
    penalty = 0.0
    for i in range(len(times) - 1):
        dt = max(times[i + 1] - times[i], 1e-4)
        penalty += SPACING_PENALTY_WEIGHT / (dt * dt)
    return penalty


def objective(interior_times):
    full_times = [MIN_TIME] + list(interior_times) + [MAX_TIME]
    full_times = sorted(full_times)
    auc_err = trapezoidal_auc(full_times) - TRUE_AUC
    return auc_err * auc_err + spacing_penalty(full_times)


def main():
    initial_interior = INITIAL_TIMES[1:-1]
    initial_loss = objective(initial_interior)

    bounds = [(MIN_TIME, MAX_TIME) for _ in initial_interior]
    result = minimize(
        objective,
        x0=np.array(initial_interior),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-12},
    )

    optimal_interior = sorted(result.x.tolist())
    optimal_times = [MIN_TIME] + optimal_interior + [MAX_TIME]
    final_loss = objective(optimal_interior)

    output_data = {
        "schema_version": 1,
        "comparator": {
            "package": "scipy.optimize.minimize (L-BFGS-B)",
            "version": __import__("scipy").__version__,
            "generated_by": "validation/comparators/sampling_design/generate_sampling_design_comparator.py",
            "role": (
                "secondary independent optimizer cross-check on the identical "
                "closed-form AUC-only + spacing-penalty objective -- not a "
                "comparison against a named optimal-design package (PFIM/PopED)"
            ),
        },
        "scenario": {
            "dose": DOSE,
            "clearance": CLEARANCE,
            "volume": VOLUME,
            "ka": KA,
            "bioavailability": BIOAVAILABILITY,
            "true_auc": TRUE_AUC,
        },
        "config": {
            "min_time": MIN_TIME,
            "max_time": MAX_TIME,
            "spacing_penalty_weight": SPACING_PENALTY_WEIGHT,
        },
        "initial_times": INITIAL_TIMES,
        "initial_loss": initial_loss,
        "optimal_times": optimal_times,
        "final_loss": final_loss,
        "scipy_success": bool(result.success),
        "scipy_message": str(result.message),
    }

    output_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "validation/comparators/sampling_design/sampling_design_comparator.json"
    )
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
        f.write("\n")

    print(f"wrote {output_path}")
    print(f"initial_loss={initial_loss} final_loss={final_loss}")
    print(f"optimal_times={optimal_times}")


if __name__ == "__main__":
    main()
