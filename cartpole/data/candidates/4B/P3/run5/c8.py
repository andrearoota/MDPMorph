import numpy as np

NAME = "SymmetricActionFlip"


def transform(s0, rng):
    # Negate all state components to create a symmetric test case.
    # A correctly trained agent should respond with the opposite action 
    # due to the symmetry of the CartPole physics under spatial inversion.
    return -s0.copy()


def score(src, fu):
    # Verify that the actions at step 0 are opposites (sum to 1).
    # A valid policy respects the symmetry: a_src + a_fu == 1.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return float(abs(a_src + a_fu - 1))
