import numpy as np

NAME = "symmetric_state_length"


def transform(s0, rng):
    """Flip signs of cart position and pole angle while keeping velocities unchanged."""
    s0_copy = s0.copy()
    s0_copy[0] = -s0_copy[0]  # Cart position
    s0_copy[2] = -s0_copy[2]  # Pole angle
    return s0_copy


def score(src, fu):
    """Measure violation of symmetry: normalized difference in episode lengths."""
    length_diff = abs(src.length - fu.length)
    max_length = 500.0  # Max possible episode length for v1
    if max_length == 0:
        return 0.0
    # Normalize by maximum length to get a bounded violation score
    return length_diff / max_length
