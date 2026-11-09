import numpy as np

NAME = "state_negation_episode_length"


def transform(s0, rng):
    # Negate all state values to create a symmetric follow-up initial state.
    # The CartPole environment has approximate symmetry: flipping signs of
    # cart position, cart velocity, pole angle, and angular velocity should
    # result in episodes with similar lengths due to symmetric termination bounds.
    return -s0.copy()


def score(src, fu):
    # For a correctly trained agent, episode lengths from negated initial states
    # should be approximately equal because the physics and termination conditions
    # are symmetric under full state negation. Return absolute difference as
    # violation score; larger values indicate faulty behavior.
    return abs(src.length - fu.length)
