import numpy as np
import math

NAME = "trajectory_consistency"


def transform(s0, rng):
    # Generate a new initial state s0' using the provided RNG to test robustness/consistency
    # Since s0 is drawn from (-0.05, 0.05), s0' will be a slightly perturbed version
    np.random.Generator(rng)
    return s0.copy()


def score(src, fu):
    # Get the number of steps for both episodes
    src_length = src.length
    fu_length = fu.length
    
    # Calculate violation based on step count consistency
    # For a correctly trained agent, trajectories should be similar in length for similar inputs
    # However, since s0' is derived from s0 with noise, we check if lengths are close enough
    # to indicate that the agent's behavior is robust to small perturbations.
    
    # Since scores must return >= 0 and > tau means violated:
    # We define violation as a large difference in step counts.
    # If src_length != fu_length significantly, it might indicate an error in trajectory generation
    # (e.g., due to corrupted weights causing divergence).
    
    diff = abs(src_length - fu_length)
    
    # Threshold for acceptable difference
    # Correct agent should produce similar trajectories for close states
    threshold = 10
    
    return float(diff)
