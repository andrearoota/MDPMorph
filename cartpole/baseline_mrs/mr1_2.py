"""MR1.2 (MDPMorph, local MDP, single-step): a slight translation of the initial state
must leave the agent's first action unchanged (discrete actions, so no threshold)."""

import numpy as np

NAME = "MR1.2"
FIXED_TAU = 0.0
GAMMA = np.array([0.02, -0.02, 0.02, -0.02])


def transform(s0, rng):
    return s0 + GAMMA


def score(src, fu):
    return float(src.actions[0] != fu.actions[0])
