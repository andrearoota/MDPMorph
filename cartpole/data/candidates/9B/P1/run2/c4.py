import numpy as np
import math

NAME = "cart_position_symmetry"


def transform(s0, rng):
    # Flip sign of cart position only (environment is symmetric around x=0)
    s1 = s0.copy()
    s1[0] = -s1[0]
    return s1


def score(src, fu):
    # For a correctly trained agent, episode lengths should be similar
    # due to environmental symmetry. A corrupted agent might violate this.
    length_diff = abs(src.length - fu.length)
    # Normalize by the average length (bounded to avoid extreme scores)
    avg_length = (src.length + fu.length) / 2
    if avg_length > 0:
        return min(length_diff / max(avg_length, 1e-6), 5.0)
    else:
        return float('inf')
