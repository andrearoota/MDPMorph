import numpy as np

NAME = "Symmetric Action Relation"


def transform(s0, rng):
    # The CartPole environment is symmetric under state reflection (x -> -x, v -> -v, theta -> -theta, w -> -w).
    # A correctly trained policy should exhibit this symmetry by taking the opposite action for mirrored states.
    # We return the negated state as the follow-up test case.
    return -s0


def score(src, fu):
    # We count the number of steps where the actions in the source and follow-up episodes are not opposites (sum != 1).
    # For a correct agent, src.actions[t] + fu.actions[t] should always equal 1.
    # A positive score indicates a violation of the symmetry relation.
    
    min_len = min(len(src), len(fu))
    mismatches = 0
    
    for t in range(min_len):
        if src.actions[t] + fu.actions[t] != 1:
            mismatches += 1
            
    return float(mismatches)
