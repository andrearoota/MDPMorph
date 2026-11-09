import numpy as np
import math

NAME = "StateNegationSymmetry"

def transform(s0, rng):
    # Negate the state vector to test for symmetry in the agent's policy and dynamics.
    # A correctly trained agent should respond symmetrically to inverted states.
    return -s0

def score(src, fu):
    # Calculate violation based on action mismatch and episode length discrepancy.
    common_steps = min(src.length, fu.length)
    # Count steps where actions are identical (violation of symmetry: 0 vs 1 should differ)
    action_match_count = np.sum(src.actions[:common_steps] == fu.actions[:common_steps])
    # Add penalty for different episode lengths (termination asymmetry)
    length_diff = abs(float(src.length - fu.length))
    return float(action_match_count + length_diff)
