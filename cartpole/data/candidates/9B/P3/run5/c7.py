import numpy as np

NAME = "state_sign_symmetry"


def transform(s0, rng):
    # Negate all observations to exploit CartPole's physical symmetry
    return -s0.copy()


def score(src, fu):
    # Count action mismatches at corresponding steps up to min length
    # For a correctly trained agent: src.action[t] != fu.action[t] should hold
    # when states are sign-negated versions of each other.
    # Score = number of violations (where actions should differ but don't)
    
    max_steps = min(len(src.states), len(fu.states))
    violations = 0
    
    for t in range(max_steps):
        src_action = src.actions[t] if t < len(src.actions) else None
        fu_action = fu.actions[t] if t < len(fu.actions) else None
        
        if src_action is not None and fu_action is not None:
            # Actions should be opposite (0 vs 1, or 1 vs 0)
            if src_action == fu_action:
                violations += 1
    
    return float(violations)
