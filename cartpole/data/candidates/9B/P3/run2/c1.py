import numpy as np

NAME = "input_symmetry"


def transform(s0, rng):
    """Negate all observation values to create a symmetric follow-up test case.
    
    This exploits the inherent symmetry of the CartPole environment around zero:
    if the agent chooses action 0 (left) for state s0, it should choose action 1 (right)
    for state -s0 when trained properly.
    """
    return -s0.copy()


def score(src, fu):
    """Count timesteps where actions are identical despite negated inputs.
    
    For a correctly trained deterministic agent with symmetric policy:
    - When inputs are negated, actions should be opposite (0↔1)
    - Counting matching actions measures violation of this symmetry
    
    Returns: float representing number of violations (higher = more violated)
    """
    violations = 0.0
    min_len = min(len(src.actions), len(fu.actions))
    
    for t in range(min_len):
        if src.actions[t] == fu.actions[t]:
            # Same action when inputs should be negated indicates policy violation
            violations += 1
    
    return float(violations)
