import numpy as np

NAME = "action_determinism"


def transform(s0, rng):
    """Return an unchanged copy to test determinism from same initial state."""
    return s0.copy()


def score(src, fu):
    """Count mismatched actions between two runs from identical initial states.
    
    For a correctly trained deterministic agent, this should always be 0.
    Corruption causing non-deterministic policy weights or activations will produce mismatches.
    """
    if src.actions.shape != fu.actions.shape:
        return float('inf')
    return int(np.sum(src.actions != fu.actions))
