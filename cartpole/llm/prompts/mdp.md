## The environment and agent as a Markov decision process

- States: s ∈ R^4 (cart position, cart velocity, pole angle, pole angular velocity).
- Actions: a ∈ {0, 1} (push left, push right).
- Transitions: s_{t+1} = f(s_t, a_t) + n_t, where f is the deterministic CartPole physics and n_t is a small bounded random noise. The source and follow-up episodes receive independent noise.
- Rewards: r_t = 1 for every step, including the step on which the episode terminates.
- Policy: the agent is a deterministic and memoryless policy π, choosing a_t = π(s_t) from the current state only.
- An episode (trace) is the sequence s_0, a_0, r_0, s_1, a_1, r_1, ..., s_T.

## Metamorphic relation template

A metamorphic relation pairs an input relation R_i between the source and follow-up test cases with an output relation R_o between their executions:

    R_i(s0, s0') ⇒ R_o(trace, trace')

In the code interface, `transform` implements R_i (it constructs s0' from s0), and `score` together with the threshold `tau` implements R_o: R_o holds when `score(trace, trace') <= tau`.
