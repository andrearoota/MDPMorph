import numpy as np

NAME = "deterministic_action_consistency"


def transform(s0, rng):
    # Add tiny perturbation to test determinism under near-identical states
    eps = 1e-8
    return s0 + eps * rng.choice([-1, 1], size=4)


def score(src, fu):
    # For a deterministic agent, first action should be identical for nearly identical initial states
    # Return absolute difference in first actions (should be 0 for correct agent)
    if len(src.actions) > 0 and len(fu.actions) > 0:
        return float(np.abs(src.actions[0] - fu.actions[0]))
    return 0.0
