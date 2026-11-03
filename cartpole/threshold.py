"""SGD threshold training (MDPMorph Step 1), on the original agent's training-suite scores.

[1]: "initializes the threshold of the MR to zero and then iteratively adjusts it ...
increasing it upon MR violations to relax constraints, and slightly decreasing it otherwise
to tighten them, using a small learning rate (from 0.001 to 0.1)". The released loops apply
para -= lr * (para - d), which moves tau towards d but never past it, so the largest training
score would always stay a violation. Here the steps are SGD on a hinge loss in units of the
MR's score spread (sigma), so they work for any score scale (LLM MRs included):

  phase 1 (SGD as in [1]): per score, in a seeded shuffled order,
      d > tau  ->  tau += lr * sigma
      else     ->  tau -= lr * lr_down_ratio * sigma
    until tau changes by < 1e-3 sigma over an epoch, or max_epochs;
  phase 2 (FP = 0 on the training suites, Figure 1): up-only steps over the same scores until
    no training score exceeds tau.

Scores never change between epochs (episodes are deterministic given the seeds), so they are
computed once and reused.
"""

import numpy as np


def train_tau(scores: np.ndarray, lr: float, lr_down_ratio: float = 0.01, max_epochs: int = 50, seed: int = 0) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    sigma = float(np.std(scores)) or float(np.max(np.abs(scores))) or 1.0
    up, down = lr * sigma, lr * lr_down_ratio * sigma
    rng = np.random.default_rng(seed)
    tau, history = 0.0, [0.0]

    epochs1 = 0
    for epochs1 in range(1, max_epochs + 1):
        before = tau
        for d in scores[rng.permutation(len(scores))]:
            tau = tau + up if d > tau else tau - down
        history.append(tau)
        if abs(tau - before) < 1e-3 * sigma:
            break
    violations_after_sgd = int(np.sum(scores > tau))

    epochs2 = 0
    while np.any(scores > tau):
        epochs2 += 1
        for d in scores[rng.permutation(len(scores))]:
            if d > tau:
                tau += up
        history.append(tau)

    return {
        "tau": tau,
        "sigma": sigma,
        "epochs_sgd": epochs1,
        "violations_after_sgd": violations_after_sgd,
        "epochs_fp_zero": epochs2,
        "max_training_score": float(scores.max()),
        "history": history,
    }
