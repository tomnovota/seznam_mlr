# Work log

One entry per work session, newest at the bottom. Numbers must cite their source.

Template:

```
## YYYY-MM-DD — Session <n>: <goal>
- Tool / AI: <e.g. Claude Code (Opus 5.5), VS Code>
- Goal:
- Done:
- Results (with source):
- Decisions (and why):
- Open items → review_log: R<n>, ...
- Next step (proposed, not yet decided):
```

---

## 2026-12-22 — Session 1: input check and repo setup
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: check the input files for safety, then prepare the environment, repo and AI working rules.
- Done:
  - Security scan of the PDF and CSVs. Found no scripts, actions, embedded files or hidden text,
    no CSV formula injection, and no prompt injection.
  - Created the `uv` project (Python 3.12, pandas, numpy, scipy, matplotlib, seaborn,
    scikit-learn, statsmodels, jupyterlab; dev: pytest, ruff) and the Jupyter kernel
    "Python (seznam-mlr)".
  - Moved the inputs to `data/raw/` and the PDF to `docs/assignment/`.
  - Wrote the Czech text (`assignment_cs.md`) and a literal English translation with translator
    notes and a glossary (`assignment_en.md`).
  - Wrote `CLAUDE.md` (working rules), this log, `review_log.md`, `ai_usage.md` and
    `scripts/ai_usage.py`.
  - Initialized git with a `.gitignore`.
- Results: first data observations are logged as R1–R5 in `review_log.md`. They come from an ad-hoc
  check, so reproduce them in a notebook.
- Decisions: work in English and translate to Czech at the end. Work step by step, discussing
  before implementing.
- Next step (proposed): Part 1, starting with loading and exploring `bids_train.csv`.

## 2026-12-23 — Session 2: initial scan, data exploration and cleaning
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: get a first picture of the assignment and data; explore each dataset, clean and prepare it.
- Done:
  - Read the assignment and scanned the files; logged R6–R8.
  - `src/seznam_mlr/data.py` (typed loading with validity checks, `bids_to_long`, a validated 1:1
    `join_bids_features`) + `tests/test_data.py` (8 tests, passing). `paths.DATA_PROCESSED`.
  - Notebooks `00_explore_bids.py` and `01_explore_features.py` (exploration → train vs test →
    cleaning/preparation), executed top to bottom.
  - Report `docs/data_exploration_cleaning.md`.
  - Ruff: B018 ignored for `notebooks/*.py` (a bare expression shows a table in a cell).
- Results (with source): see `data_exploration_cleaning.md` §3–5. Key points: test precedes train
  (N00 §1); B skips cheap auctions (N00 §2); 108 top-bid ties and 42 single-bidder auctions in
  train (N00 §6); all 380 clicks on the top online bid (N01 §6); prob ≈ logistic(f1, f2, bidder),
  R² 0.9987, and calibrated (N01 §4, §6); test features ×10 (N01 §7).
- Decisions (and why): two paired notebooks; tested load functions + processed CSVs; the test
  scale decision is deferred to Part 3 with both versions kept (user decisions). Nothing removed in
  cleaning (proposed; awaiting confirmation).
- Open items → review_log: R1–R10.
- Next step (proposed, not yet decided): Part 1, after deciding the tie and single-bidder handling
  (R4, R7).

### Session 2, continued: user questions, R6 fix, preparing for Part 1
- Answered user questions: the rescale direction (÷10 on test, by convention; reasons in the report
  §5), the wrong "midnight" wording, the list of traps per task, and readiness for Part 1.
- Fixed R6: the report §5 and N01 §7 now separate the assumption-free checks from the ones that
  assume a daily cycle. New Check A at the real boundary 02:09 → 02:10 gives k = 9.98–10.06.
- Decision (user): single-bidder auctions get price 0 as the main answer, plus revenue without them;
  1.4 is fitted on ≥ 2 bidders with zeros as a point mass (R4).
- Discussion saved for next time: tie methods and risks (R7), Seznam's view and reserve price
  (R4), what "willingness to pay" means and how to measure it (R9), Part 1 winners vs displayed
  ads (R11).

#### Handoff: start of the next session (Part 1)
1. ~~Decide on R7 (ties)~~ → **decided**: fractional 1/k (main) + seeded random check + `idxmax`
   note.
2. Decide on R9 (WTP measure). Recommended: within-auction comparison (fixed-effect regression or
   paired) + naive means with a caveat.
3. ~~Reserve-price what-if (R4)~~ → **decided: include** it in the submission (revenue vs r).
4. Then implement `src/seznam_mlr/auction.py` (second-price winner(s) and price; single bidder →
   0; ties → all tied bidders + the tied price) with pytest tests: a hand-computed example, a
   tie, a single bidder, missing bids, price ≤ winning bid.
5. Notebook `notebooks/02_part1_auctions.py`, covering 1.1–1.6 in order.
Facts to reuse (N00): 42 single-bidder auctions, 108 top ties (97 two-way, 11 three-way), bids
whole numbers 1–122, ~log-normal, within-auction correlation 0.85–0.89, B skips cheap auctions.
