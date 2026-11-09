import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Transform the initial state by negating all observations.
    # This creates a mirrored environment where left/right are swapped.
    return -s0


def score(src, fu):
    # Count steps where actions are identical in both episodes.
    # A correctly trained agent should produce symmetric actions (a vs 1-a)
    # for mirrored states, so matching actions indicate a violation.
    
    min_len = min(src.length, fu.length)
    
    violations = 0
    for t in range(min_len):
        if src.actions[t] == fu.actions[t]:
            violations += 1
            
    return float(violations)
