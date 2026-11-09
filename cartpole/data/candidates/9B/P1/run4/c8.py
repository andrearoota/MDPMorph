import numpy as np

NAME = "perturbation_episode_length_consistency"


def transform(s0, rng):
    # Add small Gaussian noise to create a semantically similar state
    noise = rng.normal(0, 0.01, size=s0.shape)
    return (s0 + noise).clip(-4.8, 4.8)


def score(src, fu):
    # For a robust agent, episode lengths should be similar under small perturbations
    # Violation is the normalized difference in episode lengths
    if src.length == 0 or fu.length == 0:
        return 0.0
    length_diff = abs(src.length - fu.length)
    max_length = max(src.length, fu.length)
    violation = length_diff / max_length
    return violation
