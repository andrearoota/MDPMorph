import numpy as np

NAME = "Initial State Action Consistency"


def transform(s0, rng):
    # Transform: Return an exact copy of the source initial state.
    # This creates a test case where the input to the agent is identical in both runs.
    # For a deterministic agent, this should yield the same action at step 0.
    return s0.copy()


def score(src, fu):
    # Score: Compare the first action taken by the agent in both episodes.
    # Since the initial states are identical (due to transform), 
    # a correctly trained deterministic agent must take the same action at t=0.
    # Noise in transitions affects s_t for t > 0, so we focus on t=0.
    
    # Get the first action from both traces
    try:
        act_src = int(src.actions[0])
        act_fu = int(fu.actions[0])
    except (IndexError, AttributeError):
        return 1.0  # Unexpected error, treat as violation
        
    if act_src != act_fu:
        return 1.0
    else:
        return 0.0
