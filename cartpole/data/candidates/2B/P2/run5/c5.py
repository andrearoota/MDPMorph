import numpy as np

NAME = "TrajectoryRobustness"


def transform(s0, rng):
    # Add small Gaussian-like noise to cart position and angular velocity
    # s0 is shape (4,)
    s0_new = s0.copy()
    
    # Use provided rng to generate noise values for cart position and angular velocity
    pos_noise = rng.uniform(-0.05, 0.05, size=1) * 2
    angle_noise = rng.uniform(-0.05, 0.05, size=1) * 2
    
    # Apply noise to cart position (index 0) and angular velocity (index 3)
    s0_new[0] += pos_noise
    s0_new[3] += angle_noise
    
    return s0_new


def score(src, fu):
    # Compare the length of the traces and the sum of rewards
    # A correctly trained agent should produce similar trajectories for related inputs.
    # If corrupted, behavior may diverge significantly.
    
    src_len = src.length
    fu_len = fu.length
    
    if src_len != fu_len:
        return abs(src_len - fu_len)
    
    sum_src_rewards = np.sum(src.rewards)
    sum_fu_rewards = np.sum(fu.rewards)
    
    if sum_src_rewards != sum_fu_rewards:
        return abs(sum_src_rewards - sum_fu_rewards)
        
    # Return 0 for perfect match in length and rewards, 
    # though we expect small differences due to noise in transform.
    # For strict testing, a small epsilon could be added here, but raw difference is sufficient.
    return 0.0
