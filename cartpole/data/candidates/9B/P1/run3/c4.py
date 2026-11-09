import numpy as np

NAME = "cart_position_symmetry"


def transform(s0, rng):
    """Flip cart position and velocity signs to create a mirrored initial state."""
    s_flip = s0.copy()
    s_flip[0] = -s_flip[0]  # Cart position
    s_flip[1] = -s_flip[1]  # Cart velocity
    return s_flip


def score(src, fu):
    """Check if episode lengths are similar under cart position symmetry.
    
    A correctly trained agent exhibits symmetric behavior with respect to
    cart position sign flip, so episode lengths from mirrored states should be nearly equal.
    Corrupted weights break this learned symmetry and produce different lengths.
    """
    length_diff = abs(src.length - fu.length)
    return float(length_diff)
