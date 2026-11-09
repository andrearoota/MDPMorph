import numpy as np

NAME = "Symmetric Initial Action"


def transform(s0, rng):
    # The CartPole environment is symmetric under state negation (x->-x, v->-v, theta->-theta, omega->-omega).
    # A correct policy should produce the mirrored action (0 <-> 1) for the mirrored state.
    # We negate the initial state to create the follow-up test case.
    return -s0


def score(src, fu):
    # Check if the actions are swapped at the first step.
    # A correct agent should satisfy: src.actions[0] + fu.actions[0] == 1 (since 0+1=1 and 1+0=1).
    # If weights are corrupted or symmetry is broken, this sum might be 0 or 2.
    action_sum = src.actions[0] + fu.actions[0]
    return abs(action_sum - 1.0)
