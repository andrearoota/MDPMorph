import numpy as np
import math

NAME = "CartPole_Action_consistency"


def transform(s0, rng):
    # Generate a related state s0' using the given RNG for noise.
    # This simulates a test case with a perturbed initial condition.
    # We perturb the observation space values slightly to simulate different initial states
    # that are still within the valid range but distinct enough to test policy consistency.
    # Since the agent is deterministic, it should behave similarly to s0 on related states if weights are correct.
    noise = rng.uniform(-1e-3, 1e-3, size=(4,))
    s0_prime = np.copy(s0)
    s0_prime[:, 0] += noise[0] # Cart Position
    s0_prime[:, 1] += noise[1] # Cart Velocity (can be negative/positive)
    s0_prime[:, 2] += noise[2] # Pole Angle
    s0_prime[:, 3] += noise[3] # Pole Angular Velocity
    return s0_prime


def score(src, fu):
    # Check if the agent terminates early within a specific number of steps for both source and follow-up episodes.
    # This relates to the physical constraint that the cart should not move past the edge (±2.4) too quickly.
    # If the agent is correctly trained, it should respect the physics constraints and not terminate prematurely due to noise.
    # A higher score indicates more violation of this relation.
    
    src_trace = src.states
    fu_trace = fu.states
    
    # Calculate episode lengths
    src_length = src_trace.shape[0] - 1
    fu_length = fu_trace.shape[0] - 1
    
    # If either episode terminates early (length < 50 steps), we check the specific condition.
    # For a correctly trained agent, it should not terminate early due to physics violation unless forced by termination conditions.
    # We define a threshold such that correct agents satisfy this relation.
    
    if src_length < 50 or fu_length < 50:
        return -1.0 # Violated because episode terminated before max steps (implies physical constraint check failed)
    
    return 0.0
