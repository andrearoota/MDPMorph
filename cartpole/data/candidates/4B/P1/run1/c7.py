import numpy as np

NAME = "State Symmetry"


def transform(s0, rng):
    # Negate all components of the state to create a physically mirrored initial condition.
    # A correctly trained agent should behave symmetrically (opposite actions) for this transformation.
    return -s0.copy()


def score(src, fu):
    # Calculate violation based on symmetry: lengths must match and actions must be bitwise negations.
    
    length_diff = abs(src.length - fu.length)
    
    # If lengths differ, the relation is violated immediately (symmetric dynamics imply same duration).
    if src.length != fu.length:
        return float(length_diff)
    
    # Check if actions are bitwise negations at every step (0 becomes 1, 1 becomes 0).
    action_mismatches = np.sum(np.abs(src.actions - (1 - fu.actions)))
    
    return float(length_diff + action_mismatches)
