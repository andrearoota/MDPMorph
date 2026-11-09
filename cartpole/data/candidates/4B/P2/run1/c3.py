import numpy as np

NAME = "Horizontal Symmetry Action Flip"


def transform(s0, rng):
    # Transform the initial state by flipping cart position and velocity.
    # This creates a horizontally mirrored physical situation.
    s_transformed = np.array([-s0[0], -s0[1], s0[2], s0[3]], dtype=np.float64)
    return s_transformed


def score(src, fu):
    # Check if the agent respects horizontal symmetry in its initial action.
    src_start_state = src.states[0]
    fu_start_state = fu.states[0]
    
    # If start states are effectively identical (e.g., x and v are 0), actions must be identical.
    if np.allclose(src_start_state, fu_start_state):
        return 0.0
    
    # Otherwise, for a correct agent respecting physics symmetry, the action should flip (0 <-> 1).
    # If actions are the same, it violates the expected symmetry relation.
    return 1.0 if src.actions[0] == fu.actions[0] else 0.0
