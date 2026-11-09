import numpy as np

NAME = "episode_length_consistency"

def transform(s0, rng):
    # Add small random perturbation to create a nearby follow-up state
    delta = 0.01 * rng.normal(size=(4,))
    return s0 + delta

def score(src, fu):
    # Return absolute difference in episode lengths; larger values indicate more violation
    return float(abs(src.length - fu.length))
