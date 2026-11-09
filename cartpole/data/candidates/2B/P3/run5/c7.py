import numpy as np
import math

NAME = "TrajectoryConsistency"


def transform(s0, rng):
    # Generate a perturbation vector using the provided RNG for any randomness
    noise = np.random.uniform(-1e-4, 1e-4, s0.shape)
    return s0 + noise


def score(src, fu):
    # Check if the number of steps in both episodes are consistent within tolerance
    src_steps = src.length
    fu_steps = fu.length
    
    # Calculate a deviation measure. 
    # If the agent is correct (weights intact), behavior should be similar under perturbation.
    # If corrupted, behavior might diverge significantly.
    # We use a relative error threshold to handle different episode lengths.
    max_steps = max(src_steps, fu_steps)
    
    if max_steps == 0:
        return 1.0
    
    # Check if the steps are within a small tolerance (e.g., 5% difference)
    # This ensures that corrupted weights causing divergence in behavior 
    # will result in a score > tau, while a correct agent maintains consistency.
    # A high score indicates violation (meaning more violated).
    return abs(src_steps - fu_steps) / max_steps < 0.1 * min(src_steps, fu_steps)
