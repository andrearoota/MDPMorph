import numpy as np
import math

NAME = "trajectory_consistency"


def transform(s0, rng):
    # Add small uniform noise to s0 components using the provided generator
    epsilon = 0.1 * rng.uniform(0, 1)
    return s0 + epsilon


def score(src, fu):
    # Calculate the absolute difference in episode lengths
    # A smaller difference implies the agent behaves similarly (robust).
    # For a correctly trained agent, this difference should be small.
    # A faulty agent might terminate early or late significantly.
    diff = abs(src.length - fu.length)
    return diff
