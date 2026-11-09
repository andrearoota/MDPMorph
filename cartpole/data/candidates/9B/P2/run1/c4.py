import numpy as np

NAME = "horizontal_reflection_consistency"


def transform(s0, rng):
    """
    Create a horizontally-reflected initial state by flipping signs of
    cart position and pole angle components. This tests that the agent's
    balancing policy is consistent under left-right reflection of the
    configuration space.
    """
    s1 = s0.copy()
    s1[0] = -s0[0]  # flip cart position
    s1[2] = -s0[2]  # flip pole angle
    return s1


def score(src, fu):
    """
    Measure action inconsistency between source and follow-up episodes.
    For a correctly trained agent, actions in reflected states should be
    similar (accounting for gravity breaking perfect symmetry). Corrupted
    weights or activations will cause large action differences.
    """
    action_diff = np.sum(np.abs(src.actions - fu.actions))
    return float(action_diff)
