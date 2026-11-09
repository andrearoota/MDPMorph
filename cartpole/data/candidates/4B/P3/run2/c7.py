import numpy as np

NAME = "DeterministicActionConsistency"


def transform(s0, rng):
    # For a deterministic agent, starting from the exact same state s0 
    # should yield the same action at step 0 in both executions.
    # We return a copy of the source state to ensure identical start conditions.
    return s0.copy()


def score(src, fu):
    # Check if the first actions are identical for the two episodes.
    # If they differ, it implies non-determinism or weight corruption in the policy.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
