import numpy as np

NAME = "Symmetric Initial Action Relation"


def transform(s0, rng):
    # Reflect the initial state across all dimensions (Cart position, velocity, angle, angular velocity).
    # This transforms a state into its physical mirror image. A correctly trained agent should choose 
    # the inverse action in the mirrored state to maintain symmetry with the environment dynamics.
    return -s0.copy()


def score(src, fu):
    # Verify that the first actions of the two episodes are complementary (0 vs 1).
    # If src.actions[0] + fu.actions[0] == 1, the relation holds (score 0.0), otherwise it is violated (score 1.0).
    if src.actions[0] + fu.actions[0] == 1:
        return 0.0
    else:
        return 1.0
