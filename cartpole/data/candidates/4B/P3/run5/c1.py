import numpy as np

NAME = "Mirror State Action Symmetry"


def transform(s0, rng):
    # Create a horizontally mirrored initial state by negating all components.
    # This relation tests if the agent's policy respects the environment's symmetry.
    return -s0.copy()


def score(src, fu):
    # Count mismatches where the follow-up action is not the bitwise negation of the source action.
    # A correct symmetric agent should output 1-a when given state -s.
    # We compare actions up to the minimum episode length as noise may cause different termination times.
    mismatches = 0
    limit = min(len(src.actions), len(fu.actions))
    
    for t in range(limit):
        expected_action = 1 - src.actions[t]
        if fu.actions[t] != expected_action:
            mismatches += 1
    
    return float(mismatches)
