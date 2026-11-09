import numpy as np

NAME = "ObservationPerturbationConsistency"


def transform(s0, rng):
    # Add small random noise to observations using the provided rng
    # This simulates a slight perturbation of the initial state
    noise = rng.uniform(-0.01, 0.01, size=4)
    fu = s0 + noise
    
    # Ensure finite values and basic validity (optional but good practice for test cases)
    # The environment handles termination based on bounds, so small perturbations should stay valid
    return fu


def score(src, fu):
    # Compare actions between source and transformed episodes
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Calculate max difference in actions (0 or 1)
    action_diff = np.abs(src_actions - fu_actions).max()
    
    # Threshold for a valid relation: small deviations should be tolerated
    # If the agent is robust, actions should be similar (diff < threshold)
    # We return 1.0 if violated (diff > threshold), else 0.0
    # A small epsilon to avoid floating point noise issues
    violation = action_diff > 0.5
    
    return float(violation)
