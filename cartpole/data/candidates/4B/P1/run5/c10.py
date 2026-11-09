import numpy as np

NAME = "State Sign Inversion Symmetry"


def transform(s0, rng):
    # The CartPole environment is symmetric under state inversion:
    # (x, v, theta, omega) -> (-x, -v, -theta, -omega).
    # A correctly trained agent should produce episodes of similar length for these states.
    # We return the negated state. We do not use rng here as no randomness is required for this deterministic transform.
    return -s0


def score(src, fu):
    # The relation holds if episode lengths are approximately equal for mirrored states.
    # A corrupted agent will likely fail this symmetry check due to weight corruption.
    # We measure violation by the absolute difference in lengths.
    return abs(float(src.length) - float(fu.length))
