import numpy as np

NAME = "deterministic_first_action_consistency"


def transform(s0, rng):
    # Return a perturbed version of s0 with tiny noise to test determinism
    eps = 1e-8
    return s0 + rng.uniform(-eps, eps, size=s0.shape)


def score(src, fu):
    # For a deterministic agent, first actions from very close states should be identical
    # Return the absolute difference (0 if identical, >0 if different)
    return float(abs(src.actions[0] - fu.actions[0]))
