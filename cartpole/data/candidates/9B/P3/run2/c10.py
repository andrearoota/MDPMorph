import numpy as np

NAME = "nearby_state_reward_consistency"


def transform(s0, rng):
    # Create related test case by adding small random perturbation to initial state
    perturbation = rng.normal(0, 0.01, size=s0.shape)
    return s0 + perturbation


def score(src, fu):
    # Measure reward and length difference between episodes from similar starting states
    reward_diff = abs(src.rewards.sum() - fu.rewards.sum())
    length_diff = abs(src.length - fu.length)
    
    # Combined violation score (higher = more violated)
    return reward_diff + 0.5 * length_diff
