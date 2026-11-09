import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Create a mirrored state by negating all components (x, v, angle, ang_vel).
    # This transformation reflects the physical symmetry of the environment.
    return -s0.copy()


def score(src, fu):
    # Check if the first action in the mirrored episode is the bitwise inverse 
    # of the first action in the original episode.
    # For a correct agent, pushing Left (0) when leaning Right corresponds to 
    # pushing Right (1) when leaning Left.
    # The score measures the deviation from this expected symmetry.
    return abs((src.actions[0] + fu.actions[0]) - 1)
