"""MR3.3 (MDPMorph, local MDP, multi-step): after a slight scaling of the initial state,
the last K states of the source and follow-up episodes stay within tau (summed L2 distance,
episodes aligned on their ends)."""

import numpy as np

NAME = "MR3.3"
K = 20
LAMBDA = 1.4


def transform(s0, rng):
    return LAMBDA * s0


def score(src, fu):
    k = min(K, len(src.states), len(fu.states))
    return float(np.sum(np.linalg.norm(src.states[-k:] - fu.states[-k:], axis=1)))
