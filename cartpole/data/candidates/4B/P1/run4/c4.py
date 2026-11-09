import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Negate all state components to create a horizontally mirrored initial state.
    # s' = [-x, -v, -theta, -omega]. In a symmetric environment, the optimal policy
    # should satisfy pi(a|s) = pi(1-a|-s).
    return -s0.copy()


def score(src, fu):
    # Count mismatches in actions between the original and mirrored episodes.
    # For a correct agent, actions in mirrored states should be bitwise negated (a + a' = 1).
    violations = 0
    
    # Check actions up to the length of the shorter episode
    min_len = min(len(src.actions), len(fu.actions))
    
    for i in range(min_len):
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1
            
    return float(violations)
