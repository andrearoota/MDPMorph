import numpy as np

NAME = "ActionSymmetry"


def transform(s0, rng):
    # In a symmetric environment, starting from -s should be equivalent 
    # to starting from s but with inverted physics directions.
    # We return the negated state. Subsequent states differ due to noise,
    # so we only compare the first action determined by the initial state.
    return -s0.copy()


def score(src, fu):
    # Check if the actions at the first step are complementary (sum to 1).
    # Actions are 0 (Left) or 1 (Right). For mirrored states, 
    # a correctly trained agent should choose opposite actions.
    
    # Ensure traces have at least one action (start state is safe).
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return float('inf')
    
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # Ideally, action for -s is 1 - action for s.
    # Check if sum equals 1 (binary actions 0 and 1).
    diff = abs(a_src + a_fu - 1.0)
    return float(diff)
