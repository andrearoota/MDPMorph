import numpy as np
import math

NAME = "Action Symmetry under State Reflection"


def transform(s0, rng):
    # Create a small random perturbation using rng to test robustness
    # while maintaining the core symmetry relation (mirroring).
    noise = rng.random(size=4) * 1e-6
    return - (s0 + noise)


def score(src, fu):
    # The relation expects actions to be inverted in the mirrored state.
    # Score measures how many steps violate this inversion (actions are same instead of opposite).
    # We compare up to the minimum length of both episodes.
    min_len = min(len(src.actions), len(fu.actions))
    violations = np.sum(src.actions[:min_len] == fu.actions[:min_len])
    return float(violations)
