import numpy as np

NAME = "cart_position_symmetry"


def transform(s0, rng):
    # Negate cart position and velocity, keep pole dynamics unchanged
    s0_transformed = np.array([-s0[0], -s0[1], s0[2], s0[3]])
    return s0_transformed


def score(src, fu):
    # For a correctly trained agent with symmetric policy, actions should be mirrored
    min_len = min(len(src.actions), len(fu.actions))
    action_diff = np.sum(np.abs(src.actions[:min_len] - (1 - fu.actions[:min_len])))
    return float(action_diff)
