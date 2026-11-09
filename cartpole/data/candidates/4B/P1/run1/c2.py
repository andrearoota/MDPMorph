import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # The CartPole environment is symmetric with respect to state inversion and action negation.
    # Specifically, if the agent is trained correctly, it should learn that for a state s, 
    # the optimal action is a, and for the inverted state -s, the optimal action is 1-a.
    # We transform the source state by negating all components to create the follow-up test case.
    # The rng argument is not used as this transformation is deterministic.
    return -s0.copy()


def score(src, fu):
    # Measure the violation of the action symmetry relation: src_actions[i] + fu_actions[i] == 1.
    # This checks if the agent respects the physics symmetry between a state and its inverse.
    
    total_violation = 0.0
    min_len = min(src.length, fu.length)
    
    for i in range(min_len):
        a_src = float(src.actions[i])
        a_fu = float(fu.actions[i])
        
        # The expected sum of actions is 1 (e.g., 0 + 1 or 1 + 0).
        total_violation += abs(a_src + a_fu - 1.0)
    
    # Additionally, check if the episode lengths are consistent, as termination conditions are symmetric.
    if src.length != fu.length:
        total_violation += abs(float(src.length - fu.length))
        
    return total_violation
