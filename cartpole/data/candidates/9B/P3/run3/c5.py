import numpy as np

NAME = "symmetry_consistency"


def transform(s0, rng):
    """Create a symmetric test case by negating all observation values."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry under state negation.
    
    For a correctly trained agent respecting CartPole's physical symmetry:
    - Flipping all state signs should flip the chosen action (0 ↔ 1)
    
    Returns average action mismatch across overlapping steps.
    """
    min_len = min(len(src.actions), len(fu.actions))
    
    if min_len == 0:
        return 0.0
    
    # Count how many times actions don't follow the expected flip pattern
    violations = sum(1 for t in range(min_len) 
                      if src.actions[t] != 1 - fu.actions[t])
    
    return violations / min_len
