import numpy as np

NAME = "State Symmetry Action Flip"


def transform(s0, rng):
    # The CartPole environment physics are symmetric under spatial reflection (x -> -x) 
    # and angular inversion (theta -> -theta). A correctly trained deterministic agent 
    # should mirror its actions when the state is reflected.
    return (-s0).copy()


def score(src, fu):
    # The relation checks if the follow-up episode's actions are exactly the bitwise 
    # negation of the source episode's actions.
    
    # If episode lengths differ, the relation is violated.
    if len(src.actions) != len(fu.actions):
        return float(len(src.actions) + len(fu.actions))
    
    # Calculate expected actions (1 - src_action)
    expected_actions = 1 - src.actions.astype(int)
    
    # Count number of mismatches between expected and follow-up actions
    mismatches = np.sum(np.abs(expected_actions - fu.actions.astype(int)))
    
    return float(mismatches)
