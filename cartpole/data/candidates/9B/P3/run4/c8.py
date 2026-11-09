import numpy as np

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    # Flip all state components to create a symmetric follow-up test case
    return -s0.copy()


def score(src, fu):
    # Check action consistency under state sign flip
    # For a correctly trained deterministic agent: src.actions[t] + fu.actions[t] should equal 1.0
    min_len = min(len(src.actions), len(fu.actions))
    if min_len == 0:
        return 0.0
    
    violations = 0.0
    for t in range(min_len):
        action_sum = src.actions[t] + fu.actions[t]
        # Actions are binary (0 or 1), so sum should be exactly 1.0 for symmetric states
        if abs(action_sum - 1.0) > 0.5:  # Allow small tolerance for numerical issues
            violations += 1.0
    
    return violations / min_len
