import numpy as np

NAME = "State Symmetry Action Check"


def transform(s0, rng):
    # Create a follow-up test case by negating the initial state vector.
    # The CartPole physics are symmetric under spatial inversion combined with action inversion.
    # A correctly trained agent should choose the opposite action for the mirrored state.
    return -s0


def score(src, fu):
    # Relation: For states s and -s (where s != 0), the actions should be opposite (sum to 1).
    # If actions are identical, it indicates a violation of the symmetry property.
    
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 1.0
    
    src_action = int(src.actions[0])
    fu_action = int(fu.actions[0])
    
    # Relation: src_action + fu_action should be 1 (i.e., different actions).
    # Violation if they are equal (0+0 or 1+1).
    if src_action == fu_action:
        return 1.0
    else:
        return 0.0
