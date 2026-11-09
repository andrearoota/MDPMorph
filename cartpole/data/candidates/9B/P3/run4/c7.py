import numpy as np

NAME = "action_stability_under_small_perturbation"


def transform(s0, rng):
    """Create a slightly perturbed initial state to test policy stability."""
    eps = 0.01
    s0_perturbed = s0 + rng.normal(size=s0.shape) * eps
    return s0_perturbed


def score(src, fu):
    """Check if small state perturbations cause large action differences."""
    # Compute perturbation magnitude
    state_diff = np.linalg.norm(src.states[0] - fu.states[0])
    
    # If states are nearly identical (within numerical tolerance), actions should match
    if state_diff < 1e-6:
        return float('inf') if src.actions[0] != fu.actions[0] else 0.0
    
    # Normalize action difference by perturbation magnitude
    # For a stable policy, action shouldn't flip with tiny perturbations
    return abs(src.actions[0] - fu.actions[0]) / max(state_diff, 1e-8)
