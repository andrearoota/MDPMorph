import numpy as np

NAME = "StateFlippedActionSymmetry"


def transform(s0, rng):
    # Negate all state variables to create a symmetric initial state.
    # A correctly trained agent should take the opposite action for this state.
    return -s0.copy()


def score(src, fu):
    # Check if actions at each step sum to 1 (indicating opposite actions).
    # Sum of deviations from 1 measures the violation strength.
    common_len = min(src.length, fu.length)
    if common_len > 0:
        src_a = src.actions[:common_len].astype(float)
        fu_a = fu.actions[:common_len].astype(float)
        deviation = np.abs((src_a + fu_a) - 1.0)
        return np.sum(deviation)
    else:
        return 0.0
