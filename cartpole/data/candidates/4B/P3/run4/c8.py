import numpy as np

NAME = "StateSymmetryActionFlip"


def transform(s0, rng):
    # Negate all state components to create a mirror image of the initial state.
    # The CartPole dynamics and reward structure are symmetric with respect to the horizontal axis (x=0).
    # A correctly trained agent should exhibit this symmetry in its policy behavior.
    return -s0


def score(src, fu):
    # Relation: If the source starts at state s, follow-up starts at -s, then action(a) must be 1 - a_src.
    # We check the first action of both episodes to ensure the symmetry holds.
    if len(src.actions) < 1 or len(fu.actions) < 1:
        return 1.0
    
    src_a = int(src.actions[0])
    fu_a = int(fu.actions[0])
    
    expected_fu_a = 1 - src_a
    
    if fu_a == expected_fu_a:
        return 0.0
    else:
        return 1.0
