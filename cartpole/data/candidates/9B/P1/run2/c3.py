import numpy as np

NAME = "action_symmetry"


def transform(s0, rng):
    """Flip all observation signs to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry between source and flipped episodes."""
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 0.0
    
    # For a symmetric policy starting from opposite initial states,
    # actions should be opposite at each time step (0 vs 1).
    violations = 0
    min_len = min(len(src.actions), len(fu.actions))
    
    for t in range(min_len):
        if src.actions[t] == fu.actions[t]:
            violations += 1
    
    return float(violations) / min_len
