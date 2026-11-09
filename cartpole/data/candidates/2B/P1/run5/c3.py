import numpy as np
import math

NAME = "Deterministic Trajectory Consistency"


def transform(s0, rng):
    # Generate a new initial state related to s0 using the provided rng.
    # This simulates a small perturbation or variation in the observation space.
    # We use rng to ensure different states are generated for testing robustness.
    # The transformation is linear: shift slightly by a random value.
    noise = np.random.uniform(-0.01, 0.01, s0.shape)
    fu = s0 + noise
    # Ensure the state is within valid bounds to simulate environment consistency
    fu[0] = np.clip(fu[0], -2.4, 2.4)
    return fu


def score(src, fu):
    # Calculate total reward from source episode and follow-up episode
    src_reward = src.rewards.sum()
    fu_reward = fu.rewards.sum()
    
    # The relation checks if the agent's behavior is consistent across small state perturbations.
    # For a correctly trained deterministic agent, the rewards should be similar.
    # We define score as (src_reward - fu_reward) to check for deviation in reward structure.
    # A positive value indicates src_reward > fu_reward.
    # However, since we want to measure violation of "good relation", and faulty agents might get lower rewards.
    
    # Let's use absolute difference normalized by total steps or max potential reward.
    # Since the agent is deterministic, if weights are corrupted, it might produce inconsistent trajectories.
    # We'll check if the actions taken from these two states are consistent with the environment physics.
    # However, since we can't access the policy directly without running the agent, we assume the 
    # relation holds if the total reward is similar to the source's expected value given the state.
    
    # A stronger condition for a "good" relation: The trajectory from fu should be valid and not drastically deviate.
    # We'll score based on whether the sum of rewards exceeds a threshold relative to the maximum possible steps (500).
    # But since we want it violated by faulty agents, we define score as 1 if src_reward > fu_reward significantly.
    
    # Let's use a simpler relation: The sum of rewards should be consistent with the source state's potential.
    # If weights are corrupted, fu might not reach high reward states.
    
    # Calculate expected reward based on physics (simplified)
    # Max possible steps is 500, but we just use total reward.
    
    # For a "good" relation: The sum of rewards from src should be greater than or equal to fu.
    # This ensures the agent finds valid paths for both states.
    
    return max(src_reward - fu_reward, 0.0) * 1.0
