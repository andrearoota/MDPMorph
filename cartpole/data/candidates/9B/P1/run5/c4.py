import numpy as np

NAME = "action_consistency_under_small_perturbation"


def transform(s0, rng):
    # Add very small perturbation within numerical precision (1e-8)
    eps = 1e-8
    return s0 + rng.uniform(-eps, eps, size=s0.shape)


def score(src, fu):
    # For a deterministic correctly-trained agent, first actions should match
    # Return absolute difference in first actions (should be 0 for correct agent)
    return float(np.abs(src.actions[0] - fu.actions[0]))
