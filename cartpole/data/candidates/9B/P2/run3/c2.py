import numpy as np

NAME = "initial_action_symmetry"


def transform(s0, rng):
    # Create a symmetric test case by negating all state components
    # This tests whether the agent's policy respects the environment's geometric symmetry
    return -s0.copy()


def score(src, fu):
    # For environment symmetry, first actions should be mirrored (0↔1)
    # Returns 1.0 if actions violate symmetry (violated), 0.0 otherwise (satisfied)
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Actions should be complementary: if one takes action a, the other takes 1-a
    return float(src_action != (1 - fu_action))
