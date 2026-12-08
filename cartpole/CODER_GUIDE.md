# Instructions for coder B (Sogol)

You and Andrea each code two sheets independently, then compare. The report gives the agreement between you (Cohen's κ) before you discuss anything, so **please don't share or discuss individual codes until both of you are done.** You don't need the repository or Python: everything you need is in this folder.

| Sheet | What you decide for each row | Rows | Codebook |
|---|---|---|---|
| `failures_B.csv` | Why this invalid candidate MR failed (RQ1) | 367 | F, which you lead |
| `levels_B.csv` | Whether this valid MR checks a single step, a part of the episode, or the whole episode (RQ2) | 82 | L, which Andrea leads |

## What is in this folder

| Path | Content |
|---|---|
| `INSTRUCTIONS.md` | This file |
| `CODEBOOKS.md` | The two codebooks (drafts until the pilot is done) |
| `pilot/` | The 20-row pilot sheets, `failures_B_pilot.csv` and `levels_B_pilot.csv` |
| `sheets/` | The full sheets, `failures_B.csv` and `levels_B.csv` |
| `data/candidates/` | Only the candidate files the sheets point to |
| `baseline_mrs/` | The nine MDPMorph relations, as examples of each level |

**Columns you fill:** `code` (exactly one code from the codebook) and `comment` (free text, optional). Leave every other column as it is.

**Columns that help you:**
- `failures`: `fail_stage` (where the funnel stopped), `fail_reason` (its message), `tau` (the trained threshold), `code_file` (the extracted code; empty when there was none), `reply_file` (the full reply, with the thinking trace in the `thinking` field).
- `levels`: `name` (the MR's own name), `file` (its code), `mdr_mean`, `nearest_baseline`, and `profile`. MRs with the same `profile` number detected exactly the same mutants, so reading them together is quicker. They are not necessarily the same relation, so still code each one from its own code.

**Saving:** any spreadsheet program is fine. In Excel, use *File → Save As → CSV UTF-8*. Keep the file names, and keep the `id` column; sorting rows is fine.

## Step 1. Codebook F and pilot

1. **Finalise codebook F** in `CODEBOOKS.md`. The draft was written from the funnel's messages. For each code: a name, a one-line definition, a rule for borderline cases, and one example `id`. Merge, split or rename codes as you see fit after looking at some rows. Read Andrea's codebook L too and note anything unclear.
2. Send your `CODEBOOKS.md` to Andrea. Andrea sends codebook L back, so you both work from one file.
3. **Pilot:** code the 20 rows of both files in `pilot/`, alone. Andrea codes the same rows.
4. **Meeting:** compare the pilot codes row by row and tighten every definition that caused a disagreement. After it, Andrea sends you the frozen `CODEBOOKS.md`. Replace yours with it, and from then on don't add or change codes until Step 3.

Pilot codes are not used in the results; the same rows appear again in the full sheets.

## Step 2. Blind coding

1. Code every row of `sheets/failures_B.csv` and `sheets/levels_B.csv` with the frozen codebook.
2. For `levels`, the code must be exactly `single-step`, `multi-step` or `global`; anything else is rejected when the sheets are merged.
3. If a codebook rule turns out to be unclear, ask Andrea about the rule, not about a specific row, and write down what you agree so both of you apply it.
4. Rough effort:
   - The 114 `extracted` rows are quick: open `reply_file` and check the end of `thinking` for a repeated passage.
   - About 250 failure rows and the 82 MRs need reading the code. In `failures`, 112 of the 137 `detects` rows have `tau` ≈ 1, which usually means the binary-score problem described in the codebook.
5. When everything is coded, send Andrea `failures_B.csv` and `levels_B.csv` from `sheets/`. Send them by e-mail or Teams, with these exact file names.

## Step 3. Resolution and report

1. Andrea merges both sheets, records the agreement, and sends you the list of rows where your codes differ.
2. In a meeting, you agree on a final code for each of those rows.
3. Andrea then sends you the table of failure codes per model. You write the RQ1 paragraph on failure categories, covering:
   - the categories (one line each, from codebook F);
   - their counts per model;
   - the agreement and κ before resolution;
   - the number of disagreements resolved.

   You also write one sentence for Threats to Validity if some codes were often confused, for example `FP-FALSE` vs `FP-TIGHT`.
