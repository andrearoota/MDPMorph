import numpy as np

NAME = "Mirror Symmetry"


def transform(s0, rng):
    # Negate all state components to create a mirrored initial state.
    # The CartPole environment dynamics are symmetric under this transformation 
    # if combined with flipping the action direction (left <-> right).
    return -s0.copy()


def score(src, fu):
    # Relation: Actions in follow-up episode should be flipped version of source actions.
    # i.e., src_action + fu_action == 1 for all steps.
    
    violations = 0
    
    # Check if episode lengths match (termination conditions are symmetric)
    if len(src.actions) != len(fu.actions):
        return float(len(src.actions)) + float(len(fu.actions))
        
    for i in range(len(src.actions)):
        # Check if actions sum to 1 (0 and 1 flip each other)
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1
            
    return float(violations)
