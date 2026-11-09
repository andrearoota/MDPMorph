import numpy as np

NAME = "SymmetricActionFlip"


def transform(s0, rng):
    # Transform the initial state by negating all observations.
    # Due to the symmetry of the CartPole environment (physics and rewards),
    # a correctly trained agent should produce a bitwise flipped action sequence.
    # This test is robust against transition noise because it checks the first action,
    # which depends only on the initial state s0.
    return -s0


def score(src, fu):
    # Relation: The first action of the follow-up episode should be the bitwise NOT of the source's first action.
    # This tests if the policy respects the symmetry of the environment at t=0.
    # Score is 1.0 if violated (actions are same), 0.0 if satisfied (actions are flipped).
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # For a symmetric agent, src_action != fu_action (one is 0, one is 1).
    # So abs(src_action - fu_action) should be 1.
    # If they are equal, symmetry is broken -> Violated.
    
    if abs(src_action - fu_action) == 1:
        return 0.0
    else:
        return 1.0
