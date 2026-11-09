import numpy as np

NAME = "Symmetry of Episode Length under State Inversion"


def transform(s0, rng):
    # The CartPole environment physics is symmetric with respect to state inversion 
    # (x -> -x, v -> -v, theta -> -theta, omega -> -omega). 
    # A correctly trained agent should achieve similar performance on the mirrored initial state.
    # We negate all components of the initial state to create the follow-up test case.
    return -s0


def score(src, fu):
    # The metamorphic relation is that the episode length (reward) should be approximately equal 
    # for the source and follow-up cases due to the symmetry of the environment physics and the agent's training.
    # We measure the absolute difference in lengths. A large difference indicates a violation.
    return abs(src.length - fu.length)
