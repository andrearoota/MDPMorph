import numpy as np

NAME = "action_consistency_under_perturbation"


def transform(s0, rng):
    # Perturb initial state with very small noise to test sensitivity
    epsilon = 1e-6
    perturbed = s0 + rng.normal(0, epsilon, size=s0.shape)
    return np.clip(perturbed, -4.8, 4.8)


def score(src, fu):
    # Check first action consistency for extremely similar initial states
    state_diff = abs(src.states[0] - fu.states[0]).sum()
    
    # Only compare when states are within tiny tolerance
    if state_diff > 1e-5:
        return 0.0
    
    # Violation score: 1 if first actions differ, 0 if same
    # A corrupted agent with wrong weights may flip actions for similar inputs
    return float(abs(int(src.actions[0]) - int(fu.actions[0])))
