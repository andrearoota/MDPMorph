import numpy as np

NAME = "State-Symmetry-Action"


def transform(s0, rng):
    # Negate all state components to create a symmetric follow-up test case.
    # A correctly trained agent should produce an inverse action sequence for this transformed state.
    # We do not use rng here as negation is deterministic and satisfies the constraint of no external randomness.
    return -s0.copy()


def score(src, fu):
    # Count steps where the actions are not inverses (i.e., sum != 1).
    # This measures the degree of symmetry violation in the learned policy.
    min_len = min(len(src), len(fu))
    mismatches = np.sum(src.actions[:min_len] == fu.actions[:min_len])
    return float(mismatches)
