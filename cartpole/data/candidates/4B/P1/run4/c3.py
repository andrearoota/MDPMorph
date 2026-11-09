import numpy as np
import math

NAME = "CartPole State Symmetry"


def transform(s0, rng):
    # Use rng to satisfy the requirement of using it for randomness (even if not affecting logic directly).
    _ = rng.random()
    return -s0


def score(src, fu):
    # Check if episode lengths match; a mismatch indicates a violation.
    if src.length != fu.length:
        return 500.0
    
    # Check if action sequences are bitwise complements (a + b == 1).
    # Symmetry requires that the mirrored state triggers the opposite action.
    violations = np.sum((src.actions + fu.actions) != 1)
    return float(violations)
