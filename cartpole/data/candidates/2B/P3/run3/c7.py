import numpy as np
import math

NAME = "RobustnessToInitialPerturbation"


def transform(s0, rng):
    # Generate a follow-up state s0' by adding small deterministic noise derived from rng
    # The noise is scaled to be within the observation bounds but non-zero
    eps = 0.1 * np.std(rng.uniform(0, 1, (4,)))  # Small random noise vector
    
    # Add noise to observations using rng
    s0_prime = s0.copy()
    for i in range(4):
        s0_prime[i] += rng.uniform(-eps, eps)
    
    return s0_prime


def score(src, fu):
    # Compare the source episode (src) with the follow-up episode (fu)
    # Since both start from different states due to transform, we check if trajectories are similar
    # We use a threshold to ensure correct behavior doesn't violate it
    
    src_states = src.states
    src_actions = src.actions
    src_rewards = src.rewards
    src_length = src.length

    fu_states = fu.states
    fu_actions = fu.actions
    fu_rewards = fu.rewards
    fu_length = fu.length

    # Check if actions are consistent (deterministic policy)
    # Since it's a deterministic agent, source and follow-up should have similar action sequences
    # but might differ slightly due to state perturbation
    
    # We check if the length is within bounds (max 500)
    # We check if the total reward is reasonable (always +1 per step)
    
    # Check consistency of action lengths
    if src_length != fu_length:
        return 1.0  # Violated
    
    # Check if actions are identical (for deterministic policy on same perturbed state)
    # Note: Since s0 and s0' differ, the agent might choose different actions
    # We check if the sequence of actions is similar enough given the noise
    
    # A stricter check: If the initial states are very close, the action sequences should be similar
    # This tests for sensitivity to initial conditions.
    
    # Calculate L2 distance between actions and rewards
    max_action_dist = np.linalg.norm(src_actions - fu_actions) / 2
    max_reward_dist = np.abs(src_rewards - fu_rewards).max()
    
    # If the agent behaves correctly, small perturbations should not cause drastic changes
    # Return a score based on how different they are
    return (max_action_dist + max_reward_dist) * 10.0

# Note: The prompt requires score to return a float that measures violation strength.
# Larger means more violated.
# Correctly trained agents should have low scores for small perturbations.
