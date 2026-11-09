import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Return the follow-up initial state by negating all components (mirroring).
    # The CartPole environment is spatially symmetric with respect to left/right actions.
    return -s0.copy()


def score(src, fu):
    # A correctly trained agent should exhibit action symmetry in mirrored states.
    # Specifically, if the agent pushes Left (0) in state s, it should push Right (1) in state -s.
    # Additionally, due to symmetric termination conditions, episode lengths should match.
    
    length_diff = abs(src.length - fu.length)
    
    # Compare actions up to the minimum episode length to handle potential truncation differences
    min_len = min(len(src.actions), len(fu.actions))
    mismatch_count = 0
    for i in range(min_len):
        if src.actions[i] != (1 - fu.actions[i]):
            mismatch_count += 1
            
    return float(length_diff + mismatch_count)
