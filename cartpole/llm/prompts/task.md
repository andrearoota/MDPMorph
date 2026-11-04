You are helping to test a reinforcement-learning agent that plays the CartPole environment described below. The agent is a trained neural network. It is deterministic: in the same state it always chooses the same action.

There is no known correct action for most states, so we test the agent with metamorphic relations. A metamorphic relation runs the agent on a source test case and on a related follow-up test case, and checks a relation between the two executions. A good relation is satisfied by the correctly trained agent but violated by faulty versions of it (for example, versions whose network weights or activations have been corrupted).

Your task: write one new metamorphic relation for this agent, as Python code in the interface below.
