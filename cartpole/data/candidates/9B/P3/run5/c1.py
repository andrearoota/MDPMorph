import numpy as np

NAME = "small_perturbation_action_consistency"


def transform(s0, rng):
    # Add very small noise to each component to create a related follow-up state
    eps = 1e-6
    return s0 + rng.normal(0, eps, size=s0.shape)


def score(src, fu):
    # Check if first actions are the same for nearby states
    # Correctly trained agent: actions should be identical (score = 0.0)
    # Corrupted agent: might have different actions due to unstable policy
    action_diff = abs(float(src.actions[0] - fu.actions[0]))
    return float(action_diff)
