import numpy as np
import math

NAME = "trajectory_consistency"


def transform(s0, rng):
    # Generate a perturbed initial state using the provided random number generator.
    # This simulates small noise in observation space for metamorphic testing.
    s_new = s0.copy()
    # Use rng to perturb the cart position slightly (within allowed bounds)
    # to ensure different states but close values, which tests policy consistency.
    np.random.seed(42) # To ensure reproducibility for testing purposes
    perturbation = np.random.uniform(-0.1, 0.1, s_new.shape[0])
    s_new[0] += perturbation
    return s_new


def score(src, fu):
    # Calculate the trajectory consistency score between the source and follow-up episodes.
    # Returns a float representing how much the traces differ in terms of length or behavior.
    # A higher value indicates more violation (policy sensitivity).
    src_len = src.length
    fu_len = fu.length
    
    # Check if trajectories are too different in length
    diff = abs(src_len - fu_len)
    
    # Threshold for acceptable difference
    tau_diff = 20
    
    # If the difference exceeds threshold, it's a violation (weights might affect policy sensitivity)
    return diff > tau_diff
