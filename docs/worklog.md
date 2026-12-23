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

## 2026-12-23 — Session 3: Part 1 (auctions)
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: implement the auction mechanics and answer Part 1 (1.1–1.6).
- Done:
  - `src/seznam_mlr/auction.py`: scalar reference `second_price`, vectorised `run_auctions`
    (winners with 1/k tie shares, price, optional reserve), `random_tiebreak`. 14 new tests in
    `tests/test_auction.py`, incl. scalar vs vectorised agreement on 500 random auctions (22 tests
    pass). Committed as `09f1771`.
  - Notebook `02_part1_auctions.py` covering 1.1–1.6, each section with checks and a "Result"
    text; per-auction prices saved to `data/processed/part1_prices.csv`.
  - Final audit: every number in the result texts checked against the executed outputs.
- Results (all N02):
  - 1.1 win % C 38.0, A 35.8, B 26.2 (1/k ties); random tie-break same within 0.02 pp, C > A in
    997/1,000 seeds; `idxmax` would swap A and C (40.3 vs 34.3).
  - 1.2 median price 13, mean 16.17, range 0–103; winner pays 78.6 % of its bid (≥ 2 bidders).
  - 1.3 revenue 16,165. Reserve what-if: best in-sample r = 4 (+0.96 %), net gain entirely from
    single-bidder auctions; below r = 0 revenue from r = 7.
  - 1.4 4.2 % point mass at 0 + log-normal (σ 0.727, median 13.0); ΔAIC to gamma 64; binned χ²
    p 0.68–0.77 (others rejected).
  - 1.5 within the same auction B −5.0 % vs A, C +7.7 % vs B, C vs A +2.2 % (p 0.15): B lowest,
    C highest but not significantly above A. Naive means (B 2nd) are biased by B's selective entry.
  - 1.6 no trend (Spearman with time 0.017, p 0.59), no lag-1 correlation, no link to feature_2;
    auctions on a 78–79 s clock (1,100 over 24 h).
- Decisions (and why): R9 decided (within-auction log-bid regression, clustered by auction, with
  checks) because B's participation is selective. Reserve r grid on whole numbers (bids are
  integers). Distribution fitted on ≥ 2-bidder prices, χ² on binned counts (prices are integers,
  so KS is invalid).
- Corrections made during the session: reserve "loses above r ≈ 6" → below r = 0 level from
  r = 7; ranking stability 998 → 997 seeds; rolling median range 9–16 → 8–17; "B 8 % less than
  C" → "C 7.7 % more than B"; B's gap not present in every quintile (Q1 −0.8 %); χ² p 0.72 → 0.77.
- Open items → review_log: R11 (confirm wording), R12 (full price list in the submission), plus
  the Part 2/3 items R1–R3, R5, R6, R8, R10.
- Next step (proposed, not yet decided): Part 2 (online auctions, bid × prob), starting with the
  join of bids and features and the online winner/price definition (second price in bid × prob
  units → price per click = next score / own prob).

