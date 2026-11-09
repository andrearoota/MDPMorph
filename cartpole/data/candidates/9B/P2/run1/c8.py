import numpy as np

NAME = "action_consistency_under_small_state_perturbation"


def transform(s0, rng):
    # Create a follow-up state that is very close to the source state
    # This creates a related test case for checking action consistency
    eps = 1e-6
    return s0 + rng.normal(0, eps, size=s0.shape)


def score(src, fu):
    # Measure how inconsistent the actions are between similar initial states
    # For a correct deterministic agent, actions should be identical early on
    max_steps = min(len(src.actions), len(fu.actions))
    if max_steps == 0:
        return 0.0
    
    # Count mismatches in action sequences
    diff_count = sum(src.actions[t] != fu.actions[t] for t in range(max_steps))
    
    # Return ratio of mismatched actions (higher = more violated)
    return diff_count / max_steps
