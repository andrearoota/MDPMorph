import numpy as np


NAME = "state_symmetry_action_flip"


def transform(s0, rng):
    # Negate all state variables for full symmetry transformation
    return -s0


def score(src, fu):
    # Check if actions are opposite in symmetric initial states
    action_diff = abs(src.actions[0] - fu.actions[0])
    # For correct agent: action_diff should be 1 (opposite actions) → score = 0
    # For corrupted agent: action_diff might be 0 (same actions) → score = 1
    return 1.0 - action_diff
