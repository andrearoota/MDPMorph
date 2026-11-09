import numpy as np
import math

NAME = "Symmetric State Action Inversion"


def transform(s0, rng):
    # Negate all state components to create a symmetric initial state.
    # The CartPole dynamics are symmetric under (x, v, theta, omega) -> (-x, -v, -theta, -omega).
    # For a deterministic agent trained on the environment, the action taken in state s
    # should be the opposite of the action taken in state -s.
    return -s0


def score(src, fu):
    # Check if the initial actions are consistent with the symmetry relation.
    # We expect src_action + fu_action == 1.
    # If they are equal (0+0 or 1+1), the relation is violated.
    # Handle potential empty action sequences for robustness, though trained agents 
    # on valid start states typically have at least one action.
    if len(src.actions) > 0 and len(fu.actions) > 0:
        a_src = int(src.actions[0])
        a_fu = int(fu.actions[0])
        if (a_src + a_fu == 1):
            return 0.0
        else:
            return 1.0
    else:
        # If no actions were taken, the relation cannot be verified on steps > 0.
        # Assuming a valid episode should have at least one action for this MR to hold.
        return 1.0
