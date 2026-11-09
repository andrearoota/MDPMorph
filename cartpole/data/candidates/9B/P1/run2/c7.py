import numpy as np

NAME = "CartPoleSymmetry"


def transform(s0, rng):
    # Mirror the state: negate all observations (position, velocity, angle, angular velocity).
    # This creates a physically symmetric counterpart to the source state.
    return -s0.copy()


def score(src, fu):
    # Compare actions up to the minimum episode length.
    min_len = min(src.length, fu.length)
    
    # Extract actions for comparison
    src_actions = src.actions[:min_len]
    fu_actions = fu.actions[:min_len]
    
    # Calculate mismatches where action_sum != 1 (i.e., both 0 or both 1)
    action_mismatch = np.sum((src_actions + fu_actions) != 1)
    
    # Also penalize length differences which indicate asymmetric termination times
    length_diff = abs(src.length - fu.length)
    
    return float(action_mismatch + length_diff)
