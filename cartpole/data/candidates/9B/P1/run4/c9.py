import numpy as np
import math

NAME = "CartPoleSymmetry"

def transform(s0, rng):
    # Negate all state components to create a mirrored environment instance.
    # This tests if the agent's policy respects the environment's spatial symmetry.
    return -s0

def score(src, fu):
    # Check action symmetry at the first step and episode length equality.
    # For a correct agent: src.actions[0] + fu.actions[0] should be 1 (one left, one right).
    # Episode lengths should be equal due to symmetric termination conditions.
    try:
        act_sum = src.actions[0] + fu.actions[0]
        len_diff = abs(src.length - fu.length)
        return float(abs(act_sum - 1.0) + len_diff)
    except (IndexError, KeyError):
        # Fallback if actions are empty (unlikely for valid episode traces)
        return float('inf')
