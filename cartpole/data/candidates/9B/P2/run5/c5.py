import numpy as np

NAME = "spatial_reflection_episode_length"


def transform(s0, rng):
    # Negate cart position and pole angle to create a spatially reflected state.
    # This transformation preserves the "upright-ness" situation for control purposes.
    s1 = s0.copy()
    s1[0] = -s0[0]  # cart position
    s1[2] = -s0[2]  # pole angle
    return s1


def score(src, fu):
    # For a well-trained agent, episode lengths should be similar under this transformation.
    # A corrupted agent may not respect the spatial symmetry and produce very different lengths.
    length_diff = abs(src.length - fu.length)
    
    # Normalize by maximum episode length (500 for v1)
    return float(length_diff / 500.0)
