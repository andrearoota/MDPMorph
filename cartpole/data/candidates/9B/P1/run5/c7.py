import numpy as np

NAME = "state_negation_action_symmetry"


def transform(s0, rng):
    # Negate all observations to create the symmetric counterpart state
    return -s0.copy()


def score(src, fu):
    # Check that actions on negated states are complementary (action + action' = 1)
    # For a correctly trained agent with symmetric policy, this should always hold
    violations = 0
    t = min(len(src.actions), len(fu.actions))
    for i in range(t):
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1
    # Return violation rate (higher is more violated)
    return violations / max(1, t)
