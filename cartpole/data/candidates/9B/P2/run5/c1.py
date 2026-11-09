import numpy as np

NAME = "episode_length_stability"

def transform(s0, rng):
    s1 = s0.copy()
    # Add small random perturbation to cart position only
    s1[0] += 0.01 * rng.uniform(-1, 1)
    return s1

def score(src, fu):
    # Return absolute difference in episode lengths
    # For a correctly trained agent with small perturbations,
    # episode lengths should be similar (not crossing termination boundaries).
    # Corrupted agents may terminate much earlier on one input.
    return abs(src.length - fu.length)
