import numpy as np
import math

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    # Negate all components of the initial state to create a symmetric test case.
    # The environment physics is invariant under sign inversion of states around equilibrium.
    return -s0.copy()


def score(src, fu):
    # Check if episode lengths match (expected for symmetric dynamics)
    if src.length != fu.length:
        return float('inf')
    
    # A correct agent should take the bitwise inverse action at each step.
    # Relation: action_src == 1 - action_fu
    mismatches = np.sum(src.actions != (1.0 - fu.actions))
    
    # Return count of violations as a float metric.
    return float(mismatches)
