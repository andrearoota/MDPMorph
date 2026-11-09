import numpy as np

NAME = "Action Symmetry on Inverted State"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored version.
    # The CartPole environment dynamics are symmetric under this transformation:
    # x->-x, v->-v, theta->-theta, omega->-omega corresponds to pushing Left<->Right.
    return -s0


def score(src, fu):
    # A correctly trained agent respects the symmetry of the environment.
    # For mirrored states s and -s, the deterministic policy should choose complementary actions (a + a' = 1).
    # The first action depends only on the initial state, so it is unaffected by subsequent independent noise.
    return abs(src.actions[0] + fu.actions[0] - 1.0)
