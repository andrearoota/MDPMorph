import numpy as np

NAME = "State Symmetry Action Consistency"


def transform(s0, rng):
    # Negate all components of the state to create a symmetric test case.
    # This tests if the agent respects the symmetry of the CartPole environment.
    return -s0


def score(src, fu):
    # Relation: Action taken on s0 should be opposite to action taken on -s0.
    # i.e., src.actions[0] + fu.actions[0] == 1.
    a_src = float(src.actions[0])
    a_fu = float(fu.actions[0])
    
    expected_sum = 1.0
    actual_sum = a_src + a_fu
    
    # Return the absolute deviation from the expected sum.
    # Score is 0 if correct (sum=1), > 0 if violated (sum=0 or 2).
    return abs(actual_sum - expected_sum)
