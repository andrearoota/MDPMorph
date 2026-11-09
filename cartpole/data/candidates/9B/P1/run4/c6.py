import numpy as np

NAME = "spatial_symmetry"


def transform(s0, rng):
    # Flip cart position and pole angle signs to test spatial symmetry
    # This tests if agent's policy respects left-right symmetry in state space
    return np.array([
        -s0[0],  # cart position flipped
        s0[1],   # cart velocity unchanged
        -s0[2],  # pole angle flipped
        s0[3]    # angular velocity unchanged
    ])


def score(src, fu):
    # For a correctly trained agent with symmetric policy, the action sequence
    # should be appropriately mirrored when state signs are flipped
    # Count mismatches between expected and actual actions under symmetry
    
    # Expected: if source had action a_t, follow-up (with flipped x and angle)
    # should have action 1 - a_t for each step t where states are valid
    violations = 0.0
    
    min_steps = min(len(src.actions), len(fu.actions))
    
    for t in range(min_steps):
        # Check if actions are properly mirrored under state sign flip
        expected_action = 1 - src.actions[t] if src.actions[t] != fu.actions[t] else 0
        
        # A correct symmetric agent should produce flipped actions
        # We measure how much the action patterns differ from perfect symmetry
        violations += abs(src.actions[t] - (1 - fu.actions[t]))
    
    return violations / min_steps
