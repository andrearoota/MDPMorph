import numpy as np

NAME = "deterministic_policy_consistency"


def transform(s0, rng):
    # Return an identical copy of s0 to test deterministic behavior.
    # For a correctly trained deterministic agent, this ensures we compare
    # executions from the exact same initial state.
    return s0.copy()


def score(src, fu):
    # Compare action sequences for both episodes starting from identical states.
    # A correctly trained deterministic agent must produce identical actions
    # at each time step where both episodes are still running.
    min_len = min(src.length, fu.length)
    
    # Compute total absolute difference in actions across the shared prefix
    action_diff = np.sum(np.abs(src.actions[:min_len] - fu.actions[:min_len]))
    
    # Return the violation score (0 for deterministic agent, >0 for corrupted)
    return float(action_diff)
