import numpy as np

NAME = "cart_position_symmetry"


def transform(s0, rng):
    s0_prime = s0.copy()
    s0_prime[0] = -s0[0]  # Negate cart position component
    return s0_prime


def score(src, fu):
    return abs(src.length - fu.length)
