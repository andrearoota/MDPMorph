import numpy as np
import math

NAME = "spatial_reflection_symmetry"


def transform(s0, rng):
    # Transform the state by reflecting across the vertical axis.
    # x (cart pos) -> -x
    # v_x (cart vel) -> -v_x
    # theta (pole angle) -> -theta
    # omega (pole ang vel) -> -omega
    return np.array([-s0[0], -s0[1], -s0[2], -s0[3]], dtype=float)


def score(src, fu):
    # Relation: Length and total reward should be identical under spatial reflection.
    length_diff = abs(src.length - fu.length)
    reward_diff = abs(np.sum(src.rewards) - np.sum(fu.rewards))
    return float(length_diff + reward_diff)
