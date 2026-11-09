import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Transform the initial state by negating all components.
    # The CartPole environment dynamics are symmetric under this transformation:
    # if (x, v, theta, omega) is a valid state, then (-x, -v, -theta, -omega) is equivalent
    # in terms of difficulty and optimal control strategy direction.
    return -s0


def score(src, fu):
    # For a correctly trained agent, the action at step 0 must be inverted relative to the
    # transformed state because the pole's lean direction determines the corrective force.
    # We check if src.actions[0] + fu.actions[0] == 1 (sum of actions is 1).
    # The score measures the deviation from this symmetry.
    return float(abs(int(src.actions[0]) + int(fu.actions[0]) - 1))
