import numpy as np

NAME = "cartpole_metamorphic"


def transform(s0, rng):
    # Generate a perturbed state by adding small noise to the source state using the provided generator.
    # This simulates a follow-up test case where initial conditions are slightly perturbed.
    noise = rng.uniform(0, 1) * 0.05
    s0_prime = np.array([s0[i] + noise for i in range(len(s0))])
    return s0_prime


def score(src, fu):
    # Compute the total reward accumulated by both episodes.
    # Since rewards are +1 per step (including termination), total reward equals episode length.
    src_total_reward = np.sum(src['rewards'])
    fu_total_reward = np.sum(fu['rewards'])
    
    # Calculate the absolute difference in total rewards between source and follow-up episodes.
    score = abs(src_total_reward - fu_total_reward)
    
    # Set a threshold tau to allow for small noise variations while penalizing significant deviations.
    # For a correctly trained agent, the traces should be similar (within noise bounds).
    # A faulty version might deviate significantly in trajectory length or behavior.
    tau = 5 
    
    return score
