import numpy as np

NAME = "action_consistency_under_perturbation"


def transform(s0, rng):
    # Create a related test case by adding small random perturbation to initial state
    return s0 + rng.normal(0, 0.01, size=s0.shape)


def score(src, fu):
    # For a deterministic agent, action sequences from similar initial states
    # should be reasonably correlated in early steps despite environmental noise
    # Count mismatches in first 5 actions as a simple violation measure
    
    max_steps = min(len(src.actions), len(fu.actions))
    violations = 0
    
    for i in range(min(max_steps, 5)):  # Check first 5 steps
        if src.actions[i] != fu.actions[i]:
            violations += 1
    
    return float(violations)
