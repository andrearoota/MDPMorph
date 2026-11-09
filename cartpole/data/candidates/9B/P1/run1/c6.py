import numpy as np

NAME = "sign_flip_symmetry"


def transform(s0, rng):
    """Flip signs of all observation dimensions to create a symmetric test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of sign-flip symmetry between source and follow-up episodes.
    
    For each time step where both episodes are still running (not terminated),
    compare actions: they should be complementary (0 vs 1) if the relation holds.
    Return count of mismatches as violation measure.
    """
    n_steps = min(len(src.actions), len(fu.actions))
    
    # Count steps where both episodes are still active
    valid_steps = [i for i in range(n_steps) if 
                    src.states[i+1][0] > -4.8 and src.states[i+1][0] < 4.8 and
                    fu.states[i+1][0] > -4.8 and fu.states[i+1][0] < 4.8 and
                    src.states[i+1][2] > -0.418 and src.states[i+1][2] < 0.418 and
                    fu.states[i+1][2] > -0.418 and fu.states[i+1][2] < 0.418]
    
    # Count action mismatches (should be complementary for sign-flipped states)
    violations = sum(1 for i in valid_steps if src.actions[i] != 1 - fu.actions[i])
    
    return float(violations)
