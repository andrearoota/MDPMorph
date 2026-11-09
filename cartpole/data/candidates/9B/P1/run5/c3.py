import numpy as np

NAME = "sign_flip_symmetry"


def transform(s0, rng):
    # Flip all state variables to test environment/action symmetry
    return -s0.copy()


def score(src, fu):
    # Measure deviation from action symmetry between source and flipped episodes
    n_steps = min(len(src.actions), len(fu.actions))
    if n_steps == 0:
        return 0.0
    
    # For symmetric agent: src.action[t] + fu.action[t] should equal 1 (opposite actions)
    violations = sum(1 for i in range(n_steps) 
                     if src.actions[i] + fu.actions[i] != 1)
    
    return violations / n_steps
