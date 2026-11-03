"""MR5 (MDPMorph, global MDP): from the same initial state, the reward sequences of the source
and follow-up episodes stay within tau (L2 distance, shorter sequence zero-padded)."""

import numpy as np

NAME = "MR5"


def _pad(a, n):
    return np.concatenate([a, np.zeros(n - len(a), dtype=a.dtype)])


def transform(s0, rng):
    return s0.copy()


def score(src, fu):
    n = max(len(src.rewards), len(fu.rewards))
    return float(np.linalg.norm(_pad(src.rewards, n) - _pad(fu.rewards, n)))
