import numpy as np
from math import pi

NAME = "trajectory_length_match"


def transform(s0, rng):
    # Generate a small random offset for the follow-up state
    # Using only the provided rng to avoid external randomness
    offset = rng.uniform(0, 1) * 0.05
    return np.array([s0[0] + offset, s0[1], s0[2], s0[3]])


def score(src, fu):
    # Calculate trajectory length for both episodes
    src_length = src.length
    fu_length = fu.length
    
    # Check if lengths are approximately equal
    # Violation occurs if the difference is significant
    diff = abs(src_length - fu_length)
    
    # Normalize by a maximum possible length (e.g., 500 steps) and use threshold tau
    # The correct agent should have similar lengths, so score is low for good matches
    max_len = 500
    normalized_diff = diff / max_len
    
    # If the difference is within a small threshold (e.g. 0.1), it's considered valid
    # We want score to be <= tau to indicate violation.
    # Wait, the prompt says: "The relation counts as violated when score > tau".
    # So if normalized_diff is large, it violates.
    # But for a correct agent, normalized_diff should be small (close to 0).
    # If the agent is corrupted, normalized_diff might be larger.
    
    # Set threshold based on a typical deviation for a good policy
    tau = 0.1
    
    return normalized_diff > tau
