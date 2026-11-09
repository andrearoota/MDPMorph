import numpy as np

NAME = "perturbation_reward_stability"

def transform(s0, rng):
    # Perturb state slightly to test policy stability
    eps = 0.01
    return s0 + rng.uniform(-eps, eps, size=4)

def score(src, fu):
    # Reward difference (episode length difference) should be small for stable agent
    return abs(src.rewards.sum() - fu.rewards.sum())
