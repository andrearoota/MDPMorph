import numpy as np

NAME = "spatial_inversion_symmetry"


def transform(s0, rng):
    # The CartPole environment exhibits spatial symmetry under horizontal inversion of all continuous state variables.
    # A correctly trained agent should respect this symmetry by taking bitwise negated actions in the mirrored episode compared to the source episode.
    return -s0


def score(src, fu):
    # We measure violation by counting action mismatches between the source and follow-up episodes.
    # For a symmetric environment and agent, actions at corresponding steps should be 1-a (bitwise NOT).
    # We also penalize length differences, as symmetric starting states should lead to identical episode lengths.
    
    max_steps = min(src.length, fu.length)
    mismatch_count = 0
    
    for t in range(max_steps):
        expected_fu_action = 1 - src.actions[t]
        if fu.actions[t] != expected_fu_action:
            mismatch_count += 1
            
    # Add penalty for length asymmetry
    length_penalty = abs(src.length - fu.length)
    
    return float(mismatch_count + length_penalty)
