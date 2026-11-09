import numpy as np
import math

NAME = "Policy Symmetry"


def transform(s0, rng):
    # Negate all state components to create a symmetric follow-up test case.
    # This exploits the spatial symmetry of the CartPole environment dynamics.
    return -s0.copy()


def score(src, fu):
    # Check if the actions at step 0 are complementary (sum to 1).
    # For a deterministic agent respecting symmetry: action(s) + action(-s) = 1.
    # Score is 0 if satisfied, 1.0 otherwise.
    return abs(float(src.actions[0] + fu.actions[0]) - 1.0)
