import numpy as np

NAME = "sign_flip_action_symmetry"


def transform(s0, rng):
    """Flip signs of all observations to create a symmetric follow-up state."""
    return -s0.copy()


def score(src, fu):
    """Check that actions are opposite when initial states are sign-flipped.
    
    A well-trained agent respects the environment's symmetry and takes
    opposite actions in s vs -s. A corrupted network may violate this.
    """
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Actions should be different (opposite) for symmetric states
    if src_action != fu_action:
        return 0.0
    else:
        return 1.0
