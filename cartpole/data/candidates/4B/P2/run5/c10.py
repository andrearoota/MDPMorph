import numpy as np

NAME = "Deterministic Policy Consistency"


def transform(s0, rng):
    # Create a follow-up initial state that is identical to the source state.
    # This tests the deterministic property of the agent: 
    # in the same state, the agent must always choose the same action.
    return s0.copy()


def score(src, fu):
    # Relation: Actions at step 0 must be identical if initial states are identical.
    # We check the first action since environment noise diverges subsequent states.
    # If actions differ, it indicates a violation of determinism (e.g., corrupted weights).
    
    if src.length == 0 or fu.length == 0:
        return 1.0
    
    try:
        if src.actions[0] != fu.actions[0]:
            return 1.0
        else:
            return 0.0
    except IndexError:
        return 1.0
