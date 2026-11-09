import numpy as np
import math

NAME = "Trajectory Consistency"


def transform(s0, rng):
    # Generate random perturbation vector for the observations using rng.
    noise = rng.uniform(-1e-5, 1e-5, s0.shape)
    return s0 + noise


def score(src, fu):
    src_episodes = src.states
    fu_episodes = fu.states
    
    # Calculate total rewards for episodes
    src_rewards = np.sum(src_episodes.rewards)
    fu_rewards = np.sum(fu_episodes.rewards)
    
    # Calculate difference in total rewards
    diff_rewards = abs(src_rewards - fu_rewards)
    
    # Threshold tau is set automatically so that correct agent never violates it.
    # For correctly trained agent, trajectories should be similar for perturbed states.
    # So score should be small (close to 0).
    # If corrupted agent behaves differently, score should be large.
    return diff_rewards
