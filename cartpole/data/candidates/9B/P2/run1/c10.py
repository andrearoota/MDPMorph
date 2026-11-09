import numpy as np

NAME = "nearby_state_action_consistency"


def transform(s0, rng):
    # Create a follow-up state with small random perturbation (within 1e-4)
    # This tests local consistency of the policy function
    eps = 1e-4
    return s0 + rng.uniform(-eps, eps, size=4)


def score(src, fu):
    # Verify both initial states are within the perturbation threshold
    diff = np.max(np.abs(src.states[0] - fu.states[0]))
    if diff > 1e-3:
        return float('inf')
    
    # For a correct deterministic policy, first actions should be identical
    # Returns 0 for consistent behavior, 1 for violation (different actions)
    action_diff = abs(src.actions[0] - fu.actions[0])
    return action_diff
