import numpy as np

NAME = "state_symmetry_action_opposite"


def transform(s0, rng):
    """Flip all state variables to create a symmetric test case."""
    return -s0.copy()


def score(src, fu):
    """Check if agent respects physical symmetry: opposite action in mirrored states."""
    # Handle edge case where episodes have no steps
    if src.length == 0 or fu.length == 0:
        return 0.0
    
    # For a properly trained deterministic agent respecting physics symmetries,
    # the action taken after negating all state variables should be opposite
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Compute violation: 0 if actions are opposite, 1 if they're not
    return int(src_action == fu_action)
