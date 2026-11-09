import numpy as np

NAME = "symmetric_state_episode_length_consistency"


def transform(s0, rng):
    # Create symmetric state by negating position and angle components
    return np.array([-s0[0], s0[1], -s0[2], s0[3]], dtype=float)


def score(src, fu):
    # For correctly trained agent: episode lengths should be similar for symmetric states
    # Violation score: absolute difference in episode lengths
    return float(abs(src.length - fu.length))
