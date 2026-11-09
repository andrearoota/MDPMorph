import numpy as np

NAME = "Symmetric Action Check"


def transform(s0, rng):
    # Transform state by negating all components to create a mirrored initial state.
    # This tests if the agent respects the symmetry of the CartPole environment.
    return -s0.copy()


def score(src, fu):
    # Relation: For a symmetric environment and deterministic policy, 
    # the action taken in the follow-up episode (mirrored state) should be the opposite 
    # of the action taken in the source episode.
    # Since noise only affects subsequent states, we check the first step where actions are determined by initial state.
    
    # Ensure both episodes have at least one action
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 1.0
    
    # Check action symmetry at step 0
    # src_actions + fu_actions should equal 1 (0+1 or 1+0)
    diff = abs((src.actions[0] + fu.actions[0]) - 1)
    return float(diff)
