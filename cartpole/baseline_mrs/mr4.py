"""MR4 (MDPMorph, global MDP): from the same initial state, the state sequences of the source
and follow-up episodes stay within tau (summed L2 distance, shorter sequence zero-padded)."""

import numpy as np

NAME = "MR4"


def _pad(a, n):
    return np.concatenate([a, np.zeros((n - len(a),) + a.shape[1:], dtype=a.dtype)])


def transform(s0, rng):
    return s0.copy()


def score(src, fu):
    n = max(len(src.states), len(fu.states))
    return float(np.sum(np.linalg.norm(_pad(src.states, n) - _pad(fu.states, n), axis=1)))
