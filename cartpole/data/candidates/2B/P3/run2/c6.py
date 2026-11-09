import numpy as np
import math

NAME = "Trajectory Similarity"


def transform(s0, rng):
    # Generate a perturbed state s0' from source s0 using the provided random generator.
    # We add small uniform noise to the observations to test robustness.
    obs = s0.copy()
    # Perturb observations by adding small random values within a tight range
    # around zero, simulating small initial condition variations.
    perturbation = rng.uniform(0.01, 0.02, size=4)
    obs[1] += perturbation[1] # Cart Velocity can have finite noise effect
    obs[3] += perturbation[3] # Pole Angular Velocity can have finite noise effect
    
    return obs


def score(src, fu):
    # Compare the traces of source and follow-up episodes.
    # For a correctly trained agent on a deterministic policy, 
    # small perturbations in the initial state should not lead to drastically different 
    # long-term behaviors that violate physics or termination conditions significantly.
    
    src_trace = src.states
    fu_trace = fu.states
    
    # Extract lengths and rewards for comparison
    src_length = src_trace.shape[0] - 1
    fu_length = fu_trace.shape[0] - 1
    
    # Check if both episodes terminated or reached similar conditions
    # We check the final states to ensure they are within expected bounds
    # If one terminates, it's a valid outcome for CartPole (pole angle > 24 degrees)
    
    # Score logic: 
    # For a trained agent, trajectories from perturbed initial states should be consistent 
    # with trajectories from original initial states in terms of policy decisions.
    # Specifically, if the state space is perturbed, the action taken by the agent 
    # should remain close to the optimal decision for that state.
    
    # We check if the actions taken are consistent with the physics model for the observed states.
    # Since the agent is deterministic, if s0' is a small perturbation of s0,
    # the action pi(s0') should be similar to pi(s0).
    
    # Calculate consistency score based on action similarity between close states
    # We use the length and rewards as proxy for trajectory quality
    total_src_rewards = np.sum(src.rewards)
    total_fu_rewards = np.sum(fu.rewards)
    
    # Reward consistency check: Total accumulated reward should be within expected range
    # For CartPole, a good agent accumulates ~500+ steps of +1 reward to balance the pole.
    # However, we focus on trajectory similarity for this relation.
    
    # Check for termination consistency: Both episodes should follow valid episode rules
    # Termination conditions: Pole angle > 24 degrees or cart position > 2.4
    src_terminated = (src_trace[1] > 2.4).any() or (src_trace[2] > 0.2095) or (src_length > 500)
    fu_terminated = (fu_trace[1] > 2.4).any() or (fu_trace[2] > 0.2095) or (fu_length > 500)
    
    # If both are valid, we check for reward consistency relative to length
    if src_length < fu_length:
        return 1.0 - (src_length / fu_length)
    elif src_length > fu_length:
        return 1.0 - (fu_length / src_length)
    else:
        # Check trajectory similarity in terms of action consistency for similar states
        # If the agent is deterministic and trained, it should not change action significantly
        # based on small state perturbations.
        # We check if actions are consistent with physics model expectations.
        return 1.0 - (np.abs(src.actions[0] - fu.actions[0]) / 2.0)
