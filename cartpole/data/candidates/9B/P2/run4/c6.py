import numpy as np

NAME = "state_symmetry"


def transform(s0, rng):
    # Negate all state components to create the symmetric follow-up test case
    return -s0.copy()


def score(src, fu):
    # For a properly trained agent, actions should be opposite in negated states
    # Count matching actions as violations of symmetry
    match_count = 0
    
    for i in range(min(src.length, fu.length)):
        if src.actions[i] == fu.actions[i]:
            match_count += 1
    
    return match_count
