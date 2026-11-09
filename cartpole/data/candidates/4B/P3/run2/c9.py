import numpy as np

NAME = "Symmetric State Action Invariance"


def transform(s0, rng):
    # Create a mirrored initial state by negating all components.
    # The CartPole environment is symmetric around the origin (x=0, theta=0).
    # A correct agent should learn that the optimal action for -s is the inverse of s.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions are inverses.
    # Relation: a_fu == 1 - a_src (i.e., src_action + fu_action == 1)
    # Score = 0 if relation holds, > 0 if violated.
    sum_actions = src.actions[0] + fu.actions[0]
    return abs(sum_actions - 1)
