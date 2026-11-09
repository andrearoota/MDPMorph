import numpy as np

NAME = "sign_flip_action_mirroring"


def transform(s0, rng):
    # Negate all state components (position, velocity, angle, angular velocity)
    # This exploits the environment's symmetry under sign flip of all states
    return -s0.copy()


def score(src, fu):
    # Check if actions are properly mirrored under sign flip
    action_diff = np.sum(np.abs(src.actions.astype(float) - (1 - fu.actions).astype(float)))
    
    # Episode length difference (normalized by max possible length of 500)
    length_diff = abs(src.length - fu.length) / 500.0
    
    return action_diff + length_diff
