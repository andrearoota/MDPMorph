import numpy as np

NAME = "Symmetry Action Invariance"


def transform(s0, rng):
    # Create a mirrored state by negating all components.
    # The environment physics are symmetric under this transformation 
    # relative to the action space (Left/Right).
    return -s0.copy()


def score(src, fu):
    # Check if the first actions satisfy the symmetry relation: pi(-s) = 1 - pi(s).
    # If the source starts with action a, the follow-up starting from -s should start with 1-a.
    # We verify this using the first action of both episodes.
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 1.0
    
    src_action = int(src.actions[0])
    fu_action = int(fu.actions[0])
    
    # Sum should be 1 (i.e., 0+1 or 1+0) if the symmetry holds.
    if src_action + fu_action == 1:
        return 0.0
    else:
        return 1.0
