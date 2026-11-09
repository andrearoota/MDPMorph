import numpy as np

NAME = "perturbation_episode_length_consistency"


def transform(s0, rng):
    # Perturb the initial state slightly to create a related test case
    perturbation = rng.normal(loc=0.0, scale=0.02, size=s0.shape)
    s1 = s0 + perturbation
    return np.clip(s1, -0.05, 0.05)


def score(src, fu):
    # Compute how different the episode lengths are
    # For a well-behaved agent, similar initial states should yield similar lengths
    length_diff = abs(src.length - fu.length)
    # Normalize by typical episode length (~500 for successful episodes)
    normalized_diff = length_diff / 500.0
    
    # Also check if either episode terminated very early (< 20 steps), which might indicate corruption
    early_termination_penalty = (1e9 if src.length < 20 else 0) + (1e9 if fu.length < 20 else 0)
    
    return normalized_diff + early_termination_penalty
