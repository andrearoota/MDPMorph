import numpy as np

NAME = "StateSymmetryActionConsistency"


def transform(s0, rng):
    # Transform the initial state by negating all components.
    # The environment physics is symmetric under this transformation.
    return -s0.copy()


def score(src, fu):
    # Relation: For a correctly trained agent, actions at step 0 should be bitwise opposite 
    # (i.e., sum to 1) when the initial states are negated.
    
    # Ensure we have action data for both episodes (should always be >= 1 step given start constraints)
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 0.0

    # Convert actions to integers safely in case of floating point representation
    src_action = int(np.round(src.actions[0]))
    fu_action = int(np.round(fu.actions[0]))

    # Check if the actions are opposite (sum should be 1)
    # If src pushes Left (0), fu should push Right (1) and vice versa.
    # Violation occurs if both are 0 or both are 1.
    if src_action + fu_action != 1:
        return 1.0
    else:
        return 0.0
