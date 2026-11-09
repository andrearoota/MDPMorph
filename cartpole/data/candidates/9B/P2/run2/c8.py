import numpy as np

NAME = "state_negation_action_flip"


def transform(s0, rng):
    """Negate all state values to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """Count steps where action doesn't flip under state negation.
    
    For a correctly trained agent with physics-aware policy, 
    π(-s) ≈ 1 - π(s) due to environment symmetry.
    A corrupted agent may violate this relation."""
    violations = 0.0
    min_steps = min(len(src.actions), len(fu.actions))
    
    for i in range(min_steps):
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1.0
    
    return float(violations)
