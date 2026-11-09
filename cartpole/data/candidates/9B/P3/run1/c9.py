import numpy as np

NAME = "symmetry_action_inversion"


def transform(s0, rng):
    """Negate all observation values to create a symmetric follow-up state."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry between source and negated states."""
    # For each time step where both episodes have actions, check if they are opposite
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    
    for t in range(min_len):
        if src.states[t].all() != 0 and fu.states[t].all() != 0:
            # Check if actions are not opposites (should be opposite for symmetry)
            if src.actions[t] == fu.actions[t]:
                violations += 1.0
    
    return violations
