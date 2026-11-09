import numpy as np

NAME = "Initial Action Robustness"


def transform(s0, rng):
    # Add a small random perturbation to the initial state using the provided RNG.
    # This tests if the policy is robust to minor variations in the starting conditions.
    perturb = rng.uniform(-0.01, 0.01, size=4)
    return s0 + perturb


def score(src, fu):
    # Check if the first action taken by the agent is identical for both source and follow-up episodes.
    # If the policy is deterministic and robust, small state changes should not flip the decision.
    # Return 0.0 if actions match, otherwise return the absolute difference (max 1).
    diff = abs(src.actions[0] - fu.actions[0])
    return float(diff)
