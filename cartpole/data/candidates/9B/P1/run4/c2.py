import numpy as np

NAME = "action_consistency_under_small_perturbation"


def transform(s0, rng):
    # Add small random perturbation to each observation
    # Keep within valid observation ranges to avoid out-of-bounds states
    eps = 0.01
    s0_copy = s0.copy()
    for i in range(4):
        delta = rng.uniform(-eps, eps)
        if i == 0:  # Cart position: (-4.8, 4.8), clip to safe range
            s0_copy[i] = np.clip(s0_copy[i] + delta, -4.7, 4.7)
        elif i == 2:  # Pole angle: (-0.418, 0.418), clip to safe range
            s0_copy[i] = np.clip(s0_copy[i] + delta, -0.4, 0.4)
        # Velocities (indices 1, 3) stay unbounded as they are already finite
    return s0_copy


def score(src, fu):
    # Count how many time steps have different actions between episodes
    # For a deterministic agent with smooth policy and correct weights,
    # this should be near 0. Corrupted weights cause erratic action changes.
    diff_count = np.sum(src.actions != fu.actions)
    return float(diff_count)
