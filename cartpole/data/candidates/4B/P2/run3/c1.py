import numpy as np

NAME = "Policy Stability under Small State Perturbation"


def transform(s0, rng):
    # Add a tiny random perturbation to the state using rng.
    # This ensures s0' is distinct from s0 but very close (robustness test).
    noise = rng.uniform(-1e-6, 1e-6, size=4)
    return s0 + noise


def score(src, fu):
    # Relation: Actions at step 0 should be identical for near-identical states.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
