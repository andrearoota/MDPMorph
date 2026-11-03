"""MR3.2 (MDPMorph, local MDP, multi-step): after a slight translation of the initial state,
the last K states of the source and follow-up episodes stay within tau (summed L2 distance,
episodes aligned on their ends)."""

import numpy as np

NAME = "MR3.2"
K = 20
GAMMA = np.array([0.02, -0.02, 0.02, -0.02])


def transform(s0, rng):
    return s0 + GAMMA


def score(src, fu):
    k = min(K, len(src.states), len(fu.states))
    return float(np.sum(np.linalg.norm(src.states[-k:] - fu.states[-k:], axis=1)))
