## Code interface

A test case is an initial state `s0` of the environment: a numpy array of 4 floats, each drawn uniformly from (-0.05, 0.05).

To execute a test case, the agent plays one episode starting from that state, until the episode ends (at most 500 steps). The source test case `s0` and the follow-up test case `transform(s0, rng)` are executed in separate environment instances, and the resulting episodes are passed to `score`.

Each episode is a `Trace` object with these fields:
- `states`: numpy array of shape (T+1, 4), the states s_0 ... s_T (the first row is the initial state)
- `actions`: numpy array of shape (T,), the actions a_0 ... a_{T-1} (0 or 1)
- `rewards`: numpy array of shape (T,), the rewards r_0 ... r_{T-1}
- `length`: the number of steps T

Access the fields as attributes, for example `src.actions[0]` or `fu.length`.

Write a Python module that defines:
- `NAME`: a short string naming the relation
- `transform(s0, rng)`: returns the follow-up initial state, a numpy array of shape (4,) with finite values. Use only the given `rng` (a `numpy.random.Generator`) for any randomness.
- `score(src, fu)`: given the source and follow-up episodes, returns a float that measures how strongly the relation is violated. Larger means more violated. The relation counts as violated when `score > tau`, where the threshold `tau` is set automatically so that the correctly trained agent never violates it.

Rules: import only `numpy` and `math`; do not read or write files or use any other randomness; the functions must not keep state between calls.

Example of the interface (a placeholder that does nothing useful, not a relation to copy):

```python
import numpy as np

NAME = "placeholder"


def transform(s0, rng):
    # Return the follow-up initial state. This placeholder returns an unchanged copy.
    return s0.copy()


def score(src, fu):
    # Return how strongly the relation is violated. This placeholder never reports a violation.
    return 0.0
```

## Answer format

Explain your relation in at most three sentences, then give the complete module in a single ```python code block.
