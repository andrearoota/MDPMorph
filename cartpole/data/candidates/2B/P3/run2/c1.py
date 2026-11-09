import numpy as np

NAME = "step_length_consistency"


def transform(s0, rng):
    # Add small uniform noise to observations to simulate a perturbed initial state
    # This ensures the follow-up episode starts from a slightly different observation space
    obs = s0.copy()
    for i in range(4):
        obs[i] += rng.uniform(-1e-3, 1e-3)
    return np.array(obs)


def score(src, fu):
    src_length = src.length
    fu_length = fu.length
    
    # Relation: The source episode should not take more steps than the follow-up episode.
    # A faulty agent might oscillate or fail to terminate quickly, leading to longer episodes.
    if src_length > fu_length:
        return src_length - fu_length
    return 0.0
