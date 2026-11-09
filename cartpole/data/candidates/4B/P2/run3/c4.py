import numpy as np

NAME = "Action Symmetry Inversion"


def transform(s0, rng):
    # Create a follow-up test case by inverting all components of the initial state.
    # The CartPole environment physics are symmetric under this transformation (x,v -> -x,-v).
    return -s0


def score(src, fu):
    # Count the number of steps where the action is not bitwise inverted compared to the source episode.
    # A correctly trained agent should produce actions a' = 1 - a for corresponding time steps.
    min_len = min(len(src.actions), len(fu.actions))
    mismatches = np.sum((src.actions[:min_len] + fu.actions[:min_len]) != 1)
    return float(mismatches)
