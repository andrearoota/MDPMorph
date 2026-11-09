import numpy as np

NAME = "Symmetric Action Policy"


def transform(s0, rng):
    # Negate the initial state to create a spatially mirrored environment.
    # A correctly trained agent should learn that negating the state requires 
    # flipping the action (left becomes right). This relation tests if the network 
    # respects the underlying physics symmetry.
    return -s0


def score(src, fu):
    # Count how many actions differ between the source and follow-up episodes.
    # A correct agent should produce mirrored actions for mirrored states.
    limit = min(len(src.actions), len(fu.actions))
    mismatches = 0
    for i in range(limit):
        if src.actions[i] != fu.actions[i]:
            mismatches += 1
    return float(mismatches)
