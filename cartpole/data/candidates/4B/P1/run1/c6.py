import numpy as np

NAME = "State Negation Action Symmetry"


def transform(s0, rng):
    # Return the negation of the initial state vector.
    # This creates a physically symmetric test case (x->-x, v->-v, theta->-theta).
    return -s0.copy()


def score(src, fu):
    # A correctly trained agent should output bitwise inverse actions for symmetric states.
    # Score is the fraction of time steps where this symmetry is violated.
    
    min_steps = min(len(src.actions), len(fu.actions))
    if min_steps == 0:
        return 0.0
        
    mismatches = 0
    for t in range(min_steps):
        # Check if actions are inverses (0 vs 1).
        # If src action is a, fu action should be 1-a.
        # Sum of actions should be 1.
        if src.actions[t] + fu.actions[t] != 1:
            mismatches += 1
            
    return float(mismatches / min_steps)
