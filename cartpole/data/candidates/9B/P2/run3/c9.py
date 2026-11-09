import numpy as np

NAME = "episode_length_stability"


def transform(s0, rng):
    """Return a slightly perturbed initial state."""
    offset = 1e-4 * np.random.uniform(-1, 1, size=4)
    return s0 + offset


def score(src, fu):
    """Measure how much the episode lengths differ between source and follow-up.
    
    For a correctly trained deterministic agent, small perturbations to the 
    initial state should produce similar episode lengths. Large differences 
    indicate potential weight corruption or other faults.
    """
    return abs(src.length - fu.length)
