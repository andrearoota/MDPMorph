import numpy as np

NAME = "action_consistency_nearby_states"


def transform(s0, rng):
    # Add a tiny perturbation to create a nearby state for comparison
    epsilon = 1e-8
    return s0 + np.array([epsilon, 0, epsilon, 0])


def score(src, fu):
    # Check if actions are identical at each step where both episodes exist
    min_len = min(len(src.actions), len(fu.actions))
    action_diffs = sum(1 for i in range(min_len) if src.actions[i] != fu.actions[i])
    return float(action_diffs / max(1, min_len))
