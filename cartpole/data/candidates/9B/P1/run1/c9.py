import numpy as np

NAME = "small_perturbation_episode_length"


def transform(s0, rng):
    """Add small random perturbation to initial state."""
    noise = rng.uniform(-0.01, 0.01, size=(4,))
    return np.clip(s0 + noise, -0.05, 0.05)


def score(src, fu):
    """Return normalized difference in episode lengths."""
    if src.length == 0:
        return 0.0
    return abs(src.length - fu.length) / src.length
