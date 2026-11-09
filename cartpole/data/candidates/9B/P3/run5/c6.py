import numpy as np

NAME = "symmetric_episode_length_consistency"


def transform(s0, rng):
    # Negate cart position and velocity while keeping pole angle/angular velocity
    # This tests symmetry consistency in the agent's behavior
    return np.array([-s0[0], -s0[1], s0[2], s0[3]])


def score(src, fu):
    # Episode lengths should be similar for symmetric starting states
    # A correctly trained agent handles these states consistently
    length_diff = abs(src.length - fu.length)
    return float(length_diff)
