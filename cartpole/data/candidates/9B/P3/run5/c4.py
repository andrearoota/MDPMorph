import numpy as np

NAME = "cart_symmetry"


def transform(s0, rng):
    """Flip cart position and pole angle signs to test left-right symmetry."""
    s0_prime = s0.copy()
    s0_prime[0] = -s0[0]  # Cart position
    s0_prime[2] = -s0[2]  # Pole angle
    return s0_prime


def score(src, fu):
    """Check if actions are opposite for sign-flipped states."""
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # For correct agent: opposite actions (sum should be 1)
    # Violation when both choose same action
    return 1.0 if src_action == fu_action else 0.0
