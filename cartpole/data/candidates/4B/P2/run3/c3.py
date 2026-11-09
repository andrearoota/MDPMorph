import numpy as np

NAME = "SymmetricActionConsistency"


def transform(s0, rng):
    # Negate all coordinates to reflect the state across the vertical axis.
    # This creates a mirrored state that requires the complementary action (1-a) 
    # for a policy trained on the symmetric environment.
    return -s0


def score(src, fu):
    # Check if the actions at step 0 are complementary (sum to 1).
    # For mirrored states s and -s, a correct policy satisfies pi(-s) = 1 - pi(s).
    # The score measures the violation of this symmetry.
    return abs(src.actions[0] + fu.actions[0] - 1.0)
