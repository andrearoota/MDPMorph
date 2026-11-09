import numpy as np

NAME = "reward_consistency"

def transform(s0, rng):
    # Add small perturbation to create a related state
    offset = 0.001 * rng.uniform(-1, 1, size=4)
    return s0 + offset

def score(src, fu):
    # For nearby states, total rewards should be close for a correct agent
    reward_diff = abs(float(src.rewards.sum()) - float(fu.rewards.sum()))
    return reward_diff
