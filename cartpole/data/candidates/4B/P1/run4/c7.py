import numpy as np

NAME = "Action symmetry under state mirroring"


def transform(s0, rng):
    # Create a mirrored state by negating all observations
    # This preserves physics symmetry: if x,v,theta,w are negated,
    # the optimal action should be flipped (left becomes right)
    return -s0.copy()


def score(src, fu):
    # Count how many steps have matching actions (which indicates violation)
    # In a correctly trained agent, mirrored states should produce opposite actions:
    #   src.action == 0 -> fu.action == 1 (left becomes right)
    #   src.action == 1 -> fu.action == 0 (right becomes left)
    # Matching actions mean the relation is violated
    
    length = min(len(src.actions), len(fu.actions))
    if length == 0:
        return 0.0
    
    mismatches = 0
    for i in range(length):
        if src.actions[i] == fu.actions[i]:
            mismatches += 1
    
    # Normalize by episode length to get a proportion of violations
    return float(mismatches) / length
