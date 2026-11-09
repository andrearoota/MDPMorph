import numpy as np

NAME = "SpatialSymmetry"


def transform(s0, rng):
    # Create a spatially mirrored initial state by negating all observations.
    # The CartPole physics is symmetric under this transformation (x->-x, v->-v, theta->-theta).
    # A correctly trained agent should choose the inverted action for the mirrored state.
    return -s0.copy()


def score(src, fu):
    # Verify that the immediate actions satisfy the symmetry relation.
    # For a correct agent, the action for (-s) should be the inverse of the action for (s).
    # Since actions are binary {0, 1}, their sum should be 1.
    if len(src.actions) > 0:
        a_src = src.actions[0]
        a_fu = fu.actions[0]
        return float(abs(a_src + a_fu - 1))
    else:
        # If no actions were taken, assume relation holds (no violation).
        return 0.0
