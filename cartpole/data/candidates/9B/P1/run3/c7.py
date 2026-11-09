import numpy as np

NAME = "state_negation_length_consistency"


def transform(s0, rng):
    # Negate all observations in the initial state to create a symmetric counterpart.
    # This exploits the physical symmetry of the CartPole environment around zero.
    return -s0.copy()


def score(src, fu):
    # For a correctly trained agent, episode lengths from negated states should be similar
    # due to symmetric environment dynamics and termination conditions.
    # Return absolute difference in episode lengths as violation measure.
    return abs(src.length - fu.length)
