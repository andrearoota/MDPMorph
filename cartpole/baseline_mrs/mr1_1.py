"""MR1.1 (MDPMorph, local MDP, single-step): a slight perturbation of the initial state
must leave the agent's first action unchanged (discrete actions, so no threshold)."""

import numpy as np

NAME = "MR1.1"
FIXED_TAU = 0.0
DELTA = 0.02


def transform(s0, rng):
    return s0 + rng.uniform(-DELTA, DELTA, size=4)


def score(src, fu):
    return float(src.actions[0] != fu.actions[0])
