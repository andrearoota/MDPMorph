import numpy as np

NAME = "state_symmetry"

def transform(s0, rng):
    # Negate all state components to create a symmetric follow-up state
    return -s0.copy()

def score(src, fu):
    # Count steps where actions are not properly inverted (0↔1)
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    for i in range(min_len):
        if src.actions[i] != (1 - fu.actions[i]):
            violations += 1
    return violations / min_len if min_len > 0 else 0.0
