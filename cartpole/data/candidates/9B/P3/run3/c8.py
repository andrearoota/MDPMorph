import numpy as np

NAME = "state_sign_flip_symmetry"


def transform(s0, rng):
    # Negate all state components to create symmetric follow-up case
    return -s0.copy()


def score(src, fu):
    # For correct agent with symmetric physics under sign flip:
    # Actions should be exactly flipped (a -> 1-a) and episode lengths identical
    action_mismatch = np.sum(np.abs(src.actions - (1 - fu.actions)))
    length_mismatch = abs(src.length - fu.length)
    
    return action_mismatch + length_mismatch
