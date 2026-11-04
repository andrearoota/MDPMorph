"""SGD threshold training (MDPMorph Step 1), on the original agent's training-suite scores.

[1]: "initializes the threshold of the MR to zero and then iteratively adjusts it ...
increasing it upon MR violations to relax constraints, and slightly decreasing it otherwise
to tighten them, using a small learning rate (from 0.001 to 0.1)". Figure 1 of the proposal
requires FP = 0 on the training suites. One SGD procedure does both, with steps in units of the
MR's score spread (sigma) so it works for any score scale (LLM MRs included):

  per epoch e = 1, 2, ..., per score in a seeded shuffled order:
      d > tau  ->  tau += lr * sigma                                   (relax on a violation)
      else     ->  tau -= lr * lr_down_ratio * sigma * decay**(e - 1)  (tighten slightly)
  stop when an epoch ends with no training score above tau and tau moved by < 1e-3 sigma
  during it (converged, as in [1]).

The tightening step decays every epoch (a standard learning-rate schedule), so tau settles just
above the largest training score instead of hovering at a ~1% violation rate. If max_epochs is
reached first, converged is False and the caller treats the MR as failing threshold training.
(The released loops use para -= lr * (para - d), which moves tau towards d but never past it, so
the largest training score would always remain a violation.)

Scores never change between epochs (episodes are deterministic given the seeds), so they are
computed once and reused.
"""

import numpy as np


def train_tau(scores: np.ndarray, lr: float, lr_down_ratio: float = 0.01, max_epochs: int = 1000,
              decay: float = 0.5, seed: int = 0) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    sigma = float(np.std(scores)) or float(np.max(np.abs(scores))) or 1.0
    up = lr * sigma
    rng = np.random.default_rng(seed)
    tau, history, converged = 0.0, [0.0], False

    epoch = 0
    for epoch in range(1, max_epochs + 1):
        before = tau
        down = lr * lr_down_ratio * sigma * decay ** (epoch - 1)
        for d in scores[rng.permutation(len(scores))]:
            tau = tau + up if d > tau else tau - down
        history.append(tau)
        if not np.any(scores > tau) and abs(tau - before) < 1e-3 * sigma:
            converged = True
            break

    return {
        "tau": tau,
        "sigma": sigma,
        "epochs": epoch,
        "converged": converged,
        "training_violations": int(np.sum(scores > tau)),
        "max_training_score": float(scores.max()),
        "history": history,
    }
