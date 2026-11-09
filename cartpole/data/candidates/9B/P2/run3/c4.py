import numpy as np

NAME = "reward_consistency"


def transform(s0, rng):
    # Add tiny perturbation (1e-8) to test policy consistency under small state changes
    return s0 + 1e-8 * rng.normal(size=4)


def score(src, fu):
    # Return absolute difference in total rewards between episodes
    return abs(src.rewards.sum() - fu.rewards.sum())
