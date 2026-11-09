import numpy as np

NAME = "Action Symmetry at Step Zero"


def transform(s0, rng):
    """
    Creates a spatially symmetric initial state by negating all components of s0.
    The CartPole environment is physically symmetric with respect to reflection (Left/Right swap).
    A correctly trained deterministic agent should choose the opposite action for the reflected state
    compared to the original state at step 0, before noise affects subsequent states.
    """
    return -s0


def score(src, fu):
    """
    Checks if the first action taken by the agent respects the spatial symmetry of the environment.
    If src starts with state s and takes action a, fu (starting with -s) should take action 1-a.
    This relation relies on step 0 actions which are deterministic functions of the initial state,
    avoiding interference from the independent noise added during episode transitions.
    """
    # Access the first action of the source episode
    a_src = src.actions[0]
    
    # Access the first action of the follow-up episode
    a_fu = fu.actions[0]
    
    # For a symmetric environment and deterministic policy, actions should be complements
    expected_a_fu = 1 - a_src
    
    if a_fu == expected_a_fu:
        return 0.0
    else:
        return 1.0
