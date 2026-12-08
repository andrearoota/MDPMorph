# Coding protocol and remaining work

How we finish the two manual codings the proposal promises, and the rest of the report. **A = Andrea, B = Sogol.** These letters are the `code_A` / `code_B` columns in both sheets.

| Sheet | File | Rows | Lead |
|---|---|---|---|
| Failure reasons (RQ1) | `data/rq1/failure_coding.csv` | 367 invalid candidates | B (Sogol) |
| Behaviour level (RQ2) | `data/rq2/mr_classification.csv` | 82 valid MRs | A (Andrea) |

The lead writes the codebook and the report paragraph. **Both of us code every row, blind to each other**, because the report gives Cohen's κ before resolution.

Order: Step 1 codebooks and pilot (together) → Step 2 blind coding (alone) → Step 3 merge, κ, resolve (together) → Step 4 report and release. Step 2 is the longest. Andrea's release tasks (Step 4b) can run during Step 2.

Andrea works in the repository; all commands run from `cartpole/` with the project venv (`../venv/Scripts/python.exe` on Windows, written `python` below). **Sogol does not need the repository**: Sogol gets a zip with the B sheets, only the candidate files they refer to, the codebooks and [CODER_GUIDE.md](CODER_GUIDE.md), which is Sogol's version of Steps 1 to 3.

---

## Step 0. Setup (Andrea)

1. Commit `analysis/coding.py`, `CODEBOOKS.md`, `CODER_GUIDE.md` and this file.
2. Build Sogol's package (pilot and full sheets for coder B, about 4 MB zipped):
   ```
   python analysis/coding.py package --coder B
   ```
   Send `data/coding/package_B.zip` to Sogol by e-mail or Teams. Do not open its sheets.
3. Make your own pilot sheets:
   ```
   python analysis/coding.py copy failures --coder A --pilot
   python analysis/coding.py copy levels   --coder A --pilot
   ```
   Both coders get the same 20 rows per sheet (fixed seed). Your sheets live in `data/coding/`, which git ignores.
4. Spreadsheet program: any is fine; the merge accepts Excel's ";" separator and UTF-8 BOM. In Excel, save with *File → Save As → CSV UTF-8*. Sorting is fine, rows are matched by `id`.

---

## Step 1. Codebooks and pilot (together, about half a day)

1. **Codebooks.** Sogol finalises codebook F (failure reasons) and Andrea codebook L (levels) in [CODEBOOKS.md](CODEBOOKS.md): for each code a name, a one-line definition, a rule for borderline cases, and one example `id`. Swap drafts before the pilot. Sogol sends codebook F back as a file; Andrea copies it into the repository.
2. **Pilot.** Each of us codes the 20 pilot rows of both sheets alone (`code` and `comment` columns). For a failure, read the file in `code_file` and, if needed, the reply in `reply_file`.
3. **Meet.** Compare row by row and tighten every definition that caused a disagreement; add the borderline rule to the codebook.
4. **Freeze both codebooks** (commit `CODEBOOKS.md`) and send Sogol the final file. From here on, a code can only be added in Step 3, never during blind coding.
5. Pilot codes are not used: the pilot rows are coded again in Step 2. The report says the codebooks were piloted on 20 rows per sheet.

---

## Step 2. Blind coding (each alone)

1. Andrea makes the full A sheets (the B sheets are already in Sogol's package):
   ```
   python analysis/coding.py copy failures --coder A
   python analysis/coding.py copy levels   --coder A
   ```
2. Code every row with the frozen codebook. Only codebook codes in `code`; doubts go in `comment`. For `levels`, the merge rejects anything other than `single-step`, `multi-step` or `global`.
3. Do not discuss individual rows until both are done. Questions about the codebook itself are fine; write down any rule you clarify and apply it to both.
4. Effort: the 114 `extracted` rows take minutes (check the end of each reply); about 250 failure rows and 82 MRs need reading the code.
5. When done, Sogol sends back `failures_B.csv` and `levels_B.csv`. Andrea saves them in `data/coding/` under exactly those names.

---

## Step 3. Merge, κ, resolution (Andrea runs, then together)

1. Merge both sheets. Each command stops with a message if a row is missing or uncoded:
   ```
   python analysis/coding.py merge failures
   python analysis/coding.py merge levels
   ```
   This fills `code_A`, `code_B` and `note` in the shared sheets, and `resolved_code` where both agree.
2. **Record κ now, before resolving anything**, and paste the output into `REPORT_NOTES.md`:
   ```
   python analysis/rq1.py --agreement data/rq1/failure_coding.csv
   python analysis/rq1.py --agreement data/rq2/mr_classification.csv
   ```
3. Meet and fill `resolved_code` for every row where it is empty, by discussion. Add a short `note` where it was a close call.
4. Commit the two shared sheets. Rerunning `rq1.py` or `rq2.py` keeps the entered codes.

---

## Step 4a. Report (`report/main.tex`)

**Sogol: failure categories** (`\todo` in RQ1 "Where candidates fail").
- Table of failure codes × model from `resolved_code`:
  ```
  python -c "import pandas as pd; d=pd.read_csv('data/rq1/failure_coding.csv'); print(pd.crosstab(d.resolved_code, d.model, margins=True))"
  ```
- In the text: agreement, κ before resolution, number of disagreements, and the codebook (the categories, one line each).
- Conclusion-validity `\todo`: mention any systematic disagreement, for example `FP-FALSE` vs `FP-TIGHT`.

**Andrea: behaviour levels** (`\todo` in RQ2 "Duplicates").
- Counts per model and prompt:
  ```
  python -c "import pandas as pd; d=pd.read_csv('data/rq2/mr_classification.csv'); print(pd.crosstab(d.resolved_code, [d.model, d.prompt], margins=True))"
  ```
- Agreement and κ, and one short example per level. Good candidates: the 19-MR group (profile 1) and one MR that detects AFRm_8 (listed in `data/rq2/mutants.csv`).
- Useful check: does P3 (the only prompt that mentions the levels) give more multi-step or global MRs?

**Both**
- Your own e-mail in the author block.
- Confirm the Author Contributions paragraph matches what each of us did, and add "both authors coded failures and levels independently".
- Final read: each reviews the other's sections.

## Step 4b. Package and release (Andrea, can run during Step 2)

1. **Track `split.json`.** In `cartpole/.gitignore`, after `!data/mutants_calibrated/*.csv`, add:
   ```
   !data/mutants_calibrated/split.json
   ```
   Commit and push. Without it, a clone cannot run the funnel or the RQ2 analysis (`run_mr.agent_names` reads it).
2. **Check a fresh clone.** Clone into a new folder, set up the venv (`NEW_MACHINE.md`), and run `python analysis/rq2.py`. It should find every MR in `data/rq2/runs/`, evaluate nothing, and write a `summary.md` identical to the committed one.
3. **Reserve the DOI.** On zenodo.org: *New upload → Reserve DOI*. Put the DOI in the Data Availability paragraph and remove that `\todo`.
4. **Archive after the report is final.**
   - Tag and push: `git tag v1.0` then `git push origin v1.0`; download the tag's source zip from GitHub.
   - Zip `data/mutants_calibrated/` (about 184 MB; the weights are not in git).
   - Upload both zips to the reserved record, add both authors and the repository link, publish.
5. **Compile.** Build `main.tex` (Overleaf, or `latexmk -pdf main.tex`), check 6 to 8 pages without references, and check that no `\todo` remains: `grep -c todo{ main.tex` should print 0.

---

## Checklist

- [ ] Package sent to Sogol; codebook F final (B), codebook L final (A), pilot done, `CODEBOOKS.md` committed
- [ ] Blind coding: A ☐ failures ☐ levels — B ☐ failures ☐ levels
- [ ] Merged; κ recorded before resolution; all disagreements resolved; sheets committed
- [ ] `split.json` tracked; fresh-clone check passed; DOI reserved
- [ ] Report: failure table + κ (B), levels counts + κ + examples (A), e-mails, contributions
- [ ] Compiled within 6 to 8 pages, no `\todo` left
- [ ] Tag, Zenodo upload with mutant weights, publish
