import numpy as np

NAME = "trajectory_consistency"


def transform(s0, rng):
    # Generate a new initial state s0' from s0 using small Gaussian noise
    # This simulates a slightly perturbed physical start due to measurement/noise
    eps = 0.1 * np.random.normal(0, 0.1, s0.shape)
    return s0 + eps


def score(src, fu):
    src_trace = src.states
    fu_trace = fu.states
    
    # Calculate the difference in trajectories based on total steps or error accumulation
    # Since the agent is deterministic given state, we check if the resulting 
    # trajectories are similar in terms of "trajectory quality" (e.g., error magnitude).
    # We compare the number of steps taken (length) or some error metric.
    # Here, we check if the total steps are similar or if the agent's behavior is consistent.
    
    # For a correctly trained agent, trajectories from close states should be similar 
    # in terms of trajectory quality (e.g., less deviation from optimal).
    # Since noise is independent, we check if the difference in performance metrics is small.
    
    # We use the length of episodes as a proxy for "trajectory quality" consistency 
    # because for a deterministic agent with similar initial states, behavior should be similar.
    # However, since noise is added at each step, we compare the total steps taken to termination.
    # If the agent is correct, it should terminate similarly or take fewer steps given the same state space proximity.
    
    src_len = src_trace.length
    fu_len = fu_trace.length
    
    # We also consider the error magnitude if available (e.g., deviation from ideal path)
    # For this problem, we use a simplified metric: the difference in episode lengths is a proxy for consistency
    # but since noise makes them different, we check if the length difference is small.
    
    # However, since the environment has independent noise, the length will differ even with same state space proximity.
    # We need to ensure the agent's behavior (actions) is consistent between close states.
    # Since the agent is deterministic, pi(s0) = pi(s0') if s0 and s0' are close in state space.
    # We check if the actions leading to termination are similar or if the trajectory quality is preserved.
    
    # Let's use a simpler metric: The difference in total steps taken. 
    # For a correctly trained agent, this should be small (close episodes).
    # Since noise is independent, we check if the length difference is bounded by a small threshold relative to episode lengths.
    
    diff_steps = abs(src_len - fu_len)
    
    # If the agent is correct, trajectories from close states should have similar lengths 
    # because the policy is deterministic and consistent across state space perturbations.
    # We set tau based on typical episode lengths (e.g., 50 steps).
    # A larger diff_steps indicates violation (agent behaves inconsistently for close states).
    
    return diff_steps
