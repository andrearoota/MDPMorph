import numpy as np

NAME = "trajectory_length_consistency"


def transform(s0, rng):
    # Add small random noise to each observation component to create a related state.
    # This tests robustness against small perturbations in the initial conditions.
    eps = 1e-4
    s0_noisy = s0.copy()
    for i in range(4):
        s0_noisy[i] += np.random.uniform(-eps, eps)
    return s0_noisy


def score(src, fu):
    # Calculate the trajectory lengths of both episodes.
    src_length = src.length
    fu_length = fu.length
    
    # Check if the trajectories are within a small tolerance (e.g., ±1 step).
    # If they differ significantly, this is considered a violation.
    diff = abs(src_length - fu_length)
    
    # Set threshold tau to 0. Correct agent should have similar lengths.
    # A higher score indicates more violated behavior (larger difference).
    return float(diff)
