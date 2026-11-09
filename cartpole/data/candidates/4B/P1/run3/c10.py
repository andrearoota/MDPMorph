import numpy as np

NAME = "Symmetric Action Invariance"


def transform(s0, rng):
    # Create the follow-up initial state by negating all components of the source state.
    # This transformation relies on the symmetry of the CartPole dynamics where 
    # reversing the physical configuration should invert the required action.
    return -s0.copy()


def score(src, fu):
    # For a correctly trained agent, Action(s) + Action(-s) should equal 1 (they are opposites).
    # If the relation holds, src.actions[0] and fu.actions[0] will be 0 and 1 in some order.
    # The score returns 0 if satisfied, and 1.0 if violated (e.g., both 0 or both 1).
    action_sum = int(src.actions[0]) + int(fu.actions[0])
    return float(abs(action_sum - 1))
