import numpy as np

NAME = "Symmetric Initial State Action Complementary"


def transform(s0, rng):
    # Transform the source state s0 to its symmetric counterpart -s0.
    # This flips the sign of cart position, velocity, pole angle, and angular velocity.
    return (-s0).copy()


def score(src, fu):
    # Check if the first actions taken in source and follow-up episodes are complementary.
    # Relation: action(s) + action(-s) == 1.
    # Violation measured as absolute difference from 1.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    expected_sum = 1.0
    return float(abs(a_src + a_fu - expected_sum))
