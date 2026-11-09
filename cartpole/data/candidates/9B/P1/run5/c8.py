import numpy as np

NAME = "reward_consistency"


def transform(s0, rng):
    # Add tiny perturbation to each observation component (within valid bounds)
    eps = 1e-5
    return s0 + eps * rng.choice([-1, 1], size=4)


def score(src, fu):
    # Measure reward difference between source and follow-up episodes
    # For a correctly trained agent with stable policy, small state perturbations
    # should yield nearly identical total rewards (both ~500 or both fail early)
    src_reward = float(src.rewards.sum())
    fu_reward = float(fu.rewards.sum())
    return abs(src_reward - fu_reward)
