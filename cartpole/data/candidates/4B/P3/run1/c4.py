import numpy as np

NAME = "Policy Stability under Small Perturbation"


def transform(s0, rng):
    # Add a small random perturbation to the initial state using the provided RNG
    noise = rng.uniform(-1e-6, 1e-6, s0.shape)
    return (s0 + noise).astype(np.float64)


def score(src, fu):
    # Check if the action taken at step zero is consistent between source and follow-up episodes.
    # A trained deterministic agent should produce the same action for nearly identical states.
    # Corrupted agents may exhibit instability or sensitivity to such tiny input changes.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    return 0.0
