import numpy as np
import math

NAME = "CartPoleSymmetry"


def transform(s0, rng):
    # Negate all state coordinates to create a mirrored initial state.
    # The agent should respond with the opposite action in this mirrored scenario.
    return -s0


def score(src, fu):
    # Check if the first action taken for the source state is the inverse
    # of the first action taken for the transformed (negated) state.
    action_src = src.actions[0]
    action_fu = fu.actions[0]
    
    # Calculate violation: 0 if symmetric (action_src == 1 - action_fu), 1 otherwise.
    return float(abs(action_src + action_fu - 1))
