import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Returns the reflection of the initial state across the vertical axis (x, v, theta, ang_v -> -x, -v, -theta, -ang_v).
    # For a physically symmetric environment and correct policy, actions should be bitwise negated.
    return -s0


def score(src, fu):
    # Counts how many steps the follow-up episode's actions violate the symmetry relation.
    # For a correct agent, fu.actions[i] should equal 1 - src.actions[i].
    min_len = min(src.length, fu.length)
    mismatches = np.sum(fu.actions[:min_len] != 1 - src.actions[:min_len])
    return float(mismatches)
