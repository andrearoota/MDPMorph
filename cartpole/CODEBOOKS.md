# Codebooks for the two manual codings

Codebook F is Sogol's Step 1 revision; codebook L is Andrea's. Both are **frozen**: no code may be added or redefined before resolution (Step 3 of `CODING_PROTOCOL.md`). The two-coder pilot was not run; the codebooks were frozen before the second, independent LLM-assisted coding pass. Code the `code` column with these names exactly.

## Codebook F: why an invalid candidate failed (frozen)

Code the root cause in the relation or reply, not merely the error message. The funnel stage is a guide, not an absolute restriction. Assign one primary code for the observed failure; do not code unrelated latent defects that would arise only at a later stage.

| Code | Name | Stage | Definition | Borderline rule | Example ID |
|---|---|---|---|---|---|
| `NC-LOOP` | Repetitive reasoning | extracted | Token limit reached without final code because reasoning repeatedly revisits the same passages or ideas without meaningful progress. | Inspect the end of `thinking`; paraphrased cycles and changing list numbers count as repetition, but ordinary reminders alone do not. | `2B_P1_run1_c1` |
| `NC-LONG` | Unfinished progressive reasoning | extracted | Token limit reached without final code while reasoning continues to make meaningful progress. | Use only if no sustained repetitive cycle accounts for the truncation; length alone cannot distinguish this from NC-LOOP. | No confirmed example in the reviewed sample; verify during pilot. |
| `EX-API` | Interface misuse | executes | Incorrect use of the trace, RNG, state or return-value interface. | Use for wrong field, indexing contract, method, state shape or return type; use EX-SHAPE for otherwise valid arrays of unequal episode lengths. | `2B_P2_run1_c1` |
| `EX-SHAPE` | Unequal trajectory lengths | executes | Elementwise operations on source and follow-up trajectories of incompatible lengths. | Check the operands, not just the exception type; malformed state shape is EX-API. | `2B_P1_run4_c4` |
| `EX-NUM` | Non-finite numerical score | executes, detects (or other stage if evidenced) | A score becomes NaN or infinite, including deliberately returning infinity. | Applies even if the failure first appears during mutant detection; do not classify as NF-BINARY merely because the score has two possible values. | `9B_P3_run4_c5` |
| `EX-OTHER` | Other execution defect | executes | Other execution-blocking defects, such as invalid imports, undefined names or invalid random bounds. | Use only after ruling out interface, trajectory-shape and non-finite-score defects. An assertion implementing an unsupported behavioral assumption is FP-FALSE when that assumption is the observed cause. | `2B_P1_run1_c4` |
| `ND-STATE` | Non-deterministic implementation | deterministic | Randomness outside the supplied RNG or persistent mutable state prevents repeatability. | Use when identical runs differ due to implementation state or uncontrolled randomness, not merely because the MR intentionally transforms its input. | `2B_P2_run1_c2` |
| `TH-NOCONV` | Threshold fitting failure | threshold | Threshold training does not attain zero training false positives within the allotted training procedure. | Use when fitting fails before a usable threshold is obtained; use NF-BINARY when a fitted threshold saturates a discrete score. | `4B_P2_run5_c3` |
| `NF-BINARY` | Discrete-score saturation | detects | An otherwise policy-dependent binary or few-valued score is bounded by the fitted threshold, preventing detection. | Inspect attainable score values, not just tau near 1. If the score is inherently invariant to the policy, prefer NF-INSENSITIVE. | `2B_P1_run5_c5` |
| `NF-INSENSITIVE` | Policy-insensitive score | detects | The score cannot distinguish faulty policies because it is constant or measures quantities fixed by the transform or determinism. | Use even for a binary score if its compared values are necessarily equal; identical initial states with deterministic first-action comparisons are an example. | `4B_P2_run1_c10` |
| `NF-LOOSE` | Overly permissive threshold | detects | A policy-dependent score has a fitted threshold too high to detect any training mutant. | Exclude structurally insensitive scores and binary/few-valued saturation. Includes large sentinel penalties and broad count-valued scores, not only continuous scores. | `4B_P1_run5_c3` |
| `FP-FALSE` | Unsupported behavioral relation | no_val_fp, executes (assertion case) | The MR relies on a behavioral symmetry, monotonicity or invariance not warranted for the correct agent. | Prefer when the assumption itself is unsupported, even if manifested as an assertion. Physical symmetry alone does not guarantee symmetry of a learned policy. | `2B_P1_run5_c1` |
| `FP-TIGHT` | Overly restrictive threshold | no_val_fp | A plausible relation fails validation because the fitted threshold does not accommodate normal variation. | Use when the relation is plausible and evidence suggests threshold sensitivity; one or two false positives alone are insufficient. If the assumption is structurally unsupported, use FP-FALSE. | `9B_P2_run1_c10` (provisional; inspect decision-boundary interpretation during pilot) |

### Pilot review notes

- Retain the 13 existing code names to preserve compatibility with the coding sheets. No merge or split is justified yet by the reviewed examples.
- EX-NUM is explicitly cross-stage: `9B_P3_run4_c5` returns infinity on an action mismatch during detection.
- NF-INSENSITIVE takes precedence over NF-BINARY for structurally invariant scores; NF-LOOSE covers broad counts and sentinel-based scores as well as continuous scores.
- FP-FALSE versus FP-TIGHT requires particular calibration because the supplied CSV contains aggregate failure counts, not per-pair traces. Treat ambiguous examples as provisional and discuss the general rule during pilot review.
- NC-LONG has no confirmed example in the reviewed sample. Keep it provisionally; reconsider only after inspecting evidence and agreeing during pilot review.

## Codebook L: behaviour level of a valid MR (frozen)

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
