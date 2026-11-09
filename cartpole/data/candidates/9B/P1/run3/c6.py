import numpy as np

NAME = "sign_flip_symmetry"


def transform(s0, rng):
    # Flip all observation signs - exploits environment symmetry under sign negation
    return -s0.copy()


def score(src, fu):
    # For a correctly trained deterministic agent, episode lengths should be identical
    # in the mirrored world. Violation measured by absolute difference.
    violation = abs(src.length - fu.length)
    return float(violation)
