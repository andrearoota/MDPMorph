import numpy as np

NAME = "Symmetric Action Invariance"


def transform(s0, rng):
    # Transform the source state by negating all components to create a mirrored 
    # initial condition. This exploits the symmetry of the CartPole physics 
    # under horizontal reflection (x -> -x, v -> -v, theta -> -theta, omega -> -omega).
    return -s0.copy()


def score(src, fu):
    # Check if the action taken in the mirrored world is complementary to the original.
    # For a correct agent respecting symmetry: a_src + a_fu == 1 (e.g., 0 <-> 1).
    # The score measures the deviation from this relation.
    # A correctly trained agent should have actions that sum to 1 (one pushes left, other pushes right).
    # If they are equal (both 0 or both 1), the symmetry is violated.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return float(abs(a_src + a_fu - 1))
