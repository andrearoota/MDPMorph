import numpy as np

NAME = "cart_pole_symmetry_consistency"


def transform(s0, rng):
    """
    Create a symmetric version of the initial state by flipping signs of
    cart position and pole angle. This tests if the agent handles left/right
    symmetry correctly in balancing the pole upright.
    """
    return np.array([-s0[0], s0[1], -s0[2], s0[3]])


def score(src, fu):
    """
    Return the absolute difference in episode lengths between source and follow-up
    executions. For a correctly trained agent, both symmetric initial states should
    lead to similar episode lengths (close to 500 steps). A corrupted agent might
    fail early in one or both cases due to wrong weights/activations not learning
    the proper balancing policy.
    """
    return abs(src.length - fu.length)
