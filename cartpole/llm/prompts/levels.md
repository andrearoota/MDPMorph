## Levels of agent behaviour

A relation can examine the agent's behaviour at one of three levels:
- Single-step: the agent's immediate decision, for example its action in the initial state.
- Multi-step: a local part of the trajectory, for example a window of steps at the beginning or end of the episode, or the reward accumulated within such a window.
- Global: the whole episode, for example the entire sequence of states or rewards.

Relations at different levels tend to reveal different faults, so consider which level your relation targets.
