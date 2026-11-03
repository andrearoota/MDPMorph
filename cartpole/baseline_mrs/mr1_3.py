"""MR1.3 (MDPMorph, local MDP, single-step): a slight scaling of the initial state
must leave the agent's first action unchanged (discrete actions, so no threshold)."""

import numpy as np

NAME = "MR1.3"
FIXED_TAU = 0.0
LAMBDA = 1.4


def transform(s0, rng):
    return LAMBDA * s0


def score(src, fu):
    return float(src.actions[0] != fu.actions[0])
