# Codebooks for the two manual codings

Drafts until the end of Step 1 of `CODING_PROTOCOL.md`: Sogol finalises codebook F, Andrea codebook L, and both are frozen after the pilot. Code the `code` column with these names exactly.

## Codebook F: why an invalid candidate failed (draft, B to finalise)

Code the **root cause in the relation or reply**, not the error message. The funnel stage narrows the choice, but trust what you read.

| Code | Stage | Definition | Hint |
|---|---|---|---|
| `NC-LOOP` | extracted | No code: the reply hit the 16,384-token limit while repeating the same passage | Look at the end of `thinking` in the reply `.json`. All 114 `extracted` rows hit the limit; this code checks that it was a loop |
| `NC-LONG` | extracted | No code: hit the limit while still reasoning, without repetition | |
| `EX-API` | executes | Misuses the interface: dict-style access, wrong field, `len()` of a scalar, wrong return type | `AttributeError`, `TypeError`, `IndexError: invalid index to scalar` |
| `EX-SHAPE` | executes | Compares episodes of different length element by element | broadcast `ValueError` |
| `EX-NUM` | executes | Score is infinite or NaN (division by zero, log of 0, ...) | `score returned inf` |
| `EX-OTHER` | executes | Any other error: forbidden import, undefined name, bad RNG bounds | |
| `ND-STATE` | deterministic | Randomness outside `rng`, or state kept between calls | all 6 rows |
| `TH-NOCONV` | threshold | Threshold training never reaches zero training FP | 2 rows |
| `NF-BINARY` | detects | 0/1 (or few-valued) score that the correct agent already violates, so τ sits at the maximum and can never be exceeded | `tau` ≈ 1 in the sheet (112 of 137 `detects` rows). Example: first-action mirror relations |
| `NF-INSENSITIVE` | detects | Score cannot react to a faulty policy: compares quantities the transform fixes, initial states only, or a constant | |
| `NF-LOOSE` | detects | Continuous score that could react, but the training range is so wide that no mutant exceeds τ | |
| `FP-FALSE` | no_val_fp | The relation is not actually true for a correct agent: assumes a symmetry, monotonicity or invariance CartPole does not have | |
| `FP-TIGHT` | no_val_fp | The relation is plausible but τ was fitted tightly to the training maximum; 1-2 validation pairs exceed it (noise, decision boundary) | 63 rows have 2 FP, 7 have 1 |

## Codebook L: behaviour level of a valid MR (final, A)

Classify by **what `score` reads from the two episodes**. Ignore `transform`.

| Code | Definition | Example |
|---|---|---|
| `single-step` | One decision per episode: `actions[0]`, or the action in one specific state | `4B_P2_run4_c10` (0/1 mismatch of the first actions) |
| `multi-step` | A bounded part of the trajectory: the first or last *k* steps, or rewards or states summed over such a window | `9B_P2_run5_c6` (actions over the first `min(T, 50)` steps) |
| `global` | The whole episode: `length`, total reward (equal to the length in CartPole), the full state, action or reward sequence, or an aggregate over all steps (mean, max, sum) | `4B_P2_run2_c9` (`abs(src.length - fu.length)`) |

Decision rules:
- If the score combines parts at different levels, code the widest one and write `mixed` in `comment`.
- A window that always covers the whole episode (for example *k* ≥ 500) is `global`.
- Calibrate on the baselines in `baseline_mrs/`: MR1.x are single-step, MR2 and MR3.x multi-step, MR4 and MR5 global.
- A comparison over `min(src.length, fu.length)` steps covers the whole shorter episode, so it is `global`; read the loop, not the docstring ("first few steps" in a comment does not make a window).
- Reading the initial state `states[0]` only as a gate or scale does not add a level: code the level of the behaviour that is compared.
- The `profile` column groups MRs with identical held-out detections. Read a group together to save time, but code each MR from its own code; identical detections do not mean identical relations.
