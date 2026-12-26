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


## 2026-12-23/24 — Session 4: Part 2 (online auctions)
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: answer Part 2 (2.1–2.5) step by step.
- Done:
  - Notebook `03_part2_online.py` covering 2.1–2.5 plus a reserve what-if, each with checks and
    a "Finding" text. N01 §4 and `data_exploration_cleaning.md` (F4′) updated with the 2.1 result.
  - `auction.py`: `online_second_price` (scalar) and `run_online_auctions` (vectorised, reuses
    `run_auctions` on bid × prob; optional reserve on the score). 11 new tests (33 pass), incl.
    prob = 1 reproduces Part 1 and scalar = vectorised on random auctions.
- Results (all N03):
  - 2.1 prob = σ(−10 + 4·f2 + w·f1), w = A 0.2, B 0.5, C 0.1, exact (max error 3e-16).
    feature_2 = impression/context factor (odds ×2.33 over its range; confirmed by clicks, coef
    4.5, CI 2.5–6.6). feature_1 = ad-quality signal with an advertiser-specific weight; the
    advertiser-level term decides 448 / 1,000 winners. Clicks add nothing beyond prob (LR p 0.93).
  - 2.3 online shares B 70.3, A 15.5, C 14.2 % (Part 1: 26.2 / 35.8 / 38.0); 453 auctions change
    hands; cause = advertiser-level click quality (equalising it restores 35.2 / 26.7 / 38.1).
  - 2.4 price per click median 9.63 (≥ 2 bidders); 69 % of the winner's bid; B pays least.
  - 2.5 realized revenue 4,548.17; expected 4,643.44 (−0.38 sd). Like-for-like vs bid ranking:
    −4.9 % revenue, +27 % expected clicks.
  - What-if: reserve on the score, best in-sample r = 1.3, +0.86 % expected.
- Decisions (and why): one notebook for Part 2; online mechanics reuse the tested Part 1 code;
  single bidder → price 0 (R14, as R4); realized revenue main, expected as check (R15); units
  note + like-for-like (R13); score reserve rather than per-click reserve (keeps the winner, so
  observed clicks stay valid).
- Open items → review_log: R16 (exact formula, Part 3 implications), R3, R6, R8, R11, R12.
- Next step (proposed, not yet decided): Part 3 (click model), starting with R3 (training rows:
  displayed only vs all) and R6 (test scale).

### Session 4, end-of-session review (2026-12-24)
- Re-read N03 against its outputs; all quoted numbers confirmed after re-execution. Fixes: an
  unused variable, one over-long text line. Ruff clean, 33 tests pass.
- Findings that may change earlier conclusions → review log:
  - **R17 (new):** bids are per click (Part 2), so 1.5's WTP ranking (B lowest) is per click; per
    impression (bid × prob) B is far ahead. Recommended: add a short computed note to N02 §1.5.
  - R11: quantified (453 auctions differ between the Part 1 winner and the displayed ad).
  - R16: the formula can reproduce `prob` on the test set (after ÷10) and reconstruct the
    displayed ad there: a strong check of R6 for Part 3; frame Part 3's "production error"
    against prob's own log-loss.
- Handoff for the next session (Part 3): decide R17 (small N02 edit) first; then R3 (training rows)
  and R6 (test scale, with the R16 formula check); R2 (test clicks for evaluation only).

### Session 4, continued: Part 1 revisited in the light of Part 2 (2026-12-24)
- Decision (user): handle R17 now, in Part 1 itself, before Part 3; confirm the two cleaning
  decisions (no outlier removal, missing bid = not taking part; no method choices in cleaning);
  tidy the review-log statuses.
- Done (N02): framing note at the top (Part 1 is answered by its stated rules; the data come from
  per-click online auctions); 1.1 note with the Part 2.3 numbers (R11); 1.3 note that 16,165 is
  revenue under the stated rules, not real income (realized 4,548.17, Part 2.5), and the
  per-click reserve counterpart (R13); 1.5 new computed subsection, WTP per impression (R17).
  Re-executed N02; all Part 1 numbers unchanged.
- Result (N02 §1.5): per impression B +60.7 % vs A (CI 55.5–66.0), C vs A −1.5 % (p 0.32): the
  ranking reverses (B highest, A ≈ C lowest). Per click, as asked: B lowest, C highest (≈ A).
- Review log: R9, R13, R14, R15, R17 → decided; R11 and R17 wording for user review.
- User reviewed and approved all N02 wording (R11, R13, R17 → decided). Session closed.
- Next step: Part 3 in a fresh session. Start with R3 (training rows), R6 (test scale, with the
  R16 formula check: reproduce prob on test and match the displayed ad to the 28 test clicks) and
  R2 (test clicks for evaluation only); then R1 (validation scheme) and R10 (bidder as feature).

## 2026-12-24 — Session 5: Part 3.1 (click model)
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: Part 3.1: define, fit and evaluate a click model; expected production error.
- Done:
  - User challenge at the start: was the plan anchored on the review-log list? Re-thought the
    setup: feature choice made explicit (bid, time, competition, prob excluded with reasons);
    error on the *losing* candidates added as a criterion; winner's-curse risk for 3.2.2 (R19).
  - Notebook `04_part3_model.py`: §3.0 labelled rows, test scale check, decisions; §3.1 six
    logistic specs, random + time-block CV, error vs prob on all candidates, chosen model,
    calibration, reweighting, bootstrap, held-out test period.
  - Updated earlier files: `data_exploration_cleaning.md` and N01 §7 (R6 decided: ÷10).
- Results (all N04):
  - 3.0: 1,000 labelled rows (B 703, A 155, C 142); displayed and lost ads overlap in features.
    Test raw → prob 1.0 everywhere, 15/28 clicks impossible; ÷10 → 28/28 on the top ad (exp. 27.2).
  - 3.1: CV can't separate M2–M4 (excess vs prob 0.004–0.005); on losers M2 MAE 0.049 and 191
    changed winners vs M3 0.007 and 29. Chosen M3 (first run; confirmed by the revised rule): logit p = −10.94 + 4.51·f2 + 0.85·[B] − 0.07·[C].
    Calibration slope 0.97; CV log-loss 0.640 (time blocks 0.644) vs floor 0.638; bootstrap sd of
    p̂ 0.022 (B) – 0.037 (A, C); |p̂ − prob| 0.0086; test log-loss 0.574 vs formula 0.576.
- Methodology discussion (user questions: test-set use, features, models, metrics, industry
  practice). Agreed and done: click-only selection rule (log-loss one-SE + calibration per
  advertiser + simplest), prob comparison as verification only; added M6 (shrunk per-bidder
  slopes, nested λ) and a GBM benchmark; NE and AUC reported; OOF predictions in the
  verification; disclosure that 3.0.2 used test clicks for preprocessing only.
  Result: M3 still chosen (M2 out on C calibration z = −2.01, borderline); GBM worst (log-loss
  0.647, 99 changed winners); M6 λ = 3, between M5 and M4. Changed winners for M3: 27 (OOF).
- Follow-up (user questions on tuning, imbalance, <2 bidders, ÷10, uses of prob): R21 raised
  and done: GBM tuned in nested CV (chose depth 1), folds stratified by bidder × click. M3 now
  also best on log-loss (0.640); calibration slope 0.97; M6 λ poorly determined (0.3 vs 3).
- Decisions: R1, R2, R3, R6, R8, R10, R18, R20 (M3), R21 decided (user).
- Part 3.1 committed (c4d300b).
- Part 3.2 (N04 §3.2): M3 on test (÷10): mean p̂ A 0.152, B 0.294, C 0.143; vs formula MAE
  0.013, systematic −0.012…−0.013 (test at the sparse low end of feature_2). Predictions saved to
  `data/processed/part3_test_predictions.csv`. **Expected total revenue 301.5** (26.2 expected
  clicks; 5 single-bidder auctions at 0); sd model 50.0 (95 % 210.9–406.3), clicks 65.7,
  combined 82.6. Checks: valued with formula 316.7; historical expected 326.7, realized 319.2;
  same winner as historical in 99/100. R19: no optimism (self-valuation −3.0 % on average).
  3.1.6 production-error text extended (systematic error in thin input regions).
- Test-set role discussed (R22): test = required application (3.2) + out-of-period stress test;
  headline production error from a temporal holdout inside train (pipeline rerun on 02:10–19:37,
  scored on 19:38–23:59). Result: the past-only pipeline picks M1 (feature_2 slope not
  identified on the narrow daytime range: 2.36, CI −0.86–5.58); in the evening M1 over-predicts
  clicks by 56 %, feature_2 models by ≈ 30 %. Production error framed as two regimes (inside vs
  outside the training range). GBM best on the holdout, unexplained (R22).
- Nested random CV (whole pipeline per outer fold, 5 folds): excess 0.004 (se 0.002), Σ p̂ /
  clicks 1.000 vs temporal 0.058 / 1.56; **all 5 folds choose M2**, not M3 (calibration check
  loses power at 800 rows; pooled C 46.1 vs 35, z −2.01) → R23 (selection rule unstable), open.
  R19, R22 decided.
- Part 3.2 + holdout + nested CV committed (1c7563a).
- Decisions (user): R23 (a) keep M3, instability reported; R12 prices as a CSV in the zip with a
  part shown; R16 state the recovered formula openly. No review items open.
- Engineering: learners, CV, selection, nested CV and bootstrap moved to
  `src/seznam_mlr/clickmodel.py`; long-table auction helpers to `auction.py`; disk cache
  `src/seznam_mlr/cache.py` (key = settings + data + module source; `RECOMPUTE` flag). Folds and
  bootstrap run in parallel (joblib, one thread per worker). 9 new tests (46 pass). N04 cold run
  ≈ 47 s (was ≈ 10 min), warm ≈ 23 s; all outputs identical to before.
  Side observation in a test: on a synthetic sample even the true probabilities can fail the
  |z| < 2 per-advertiser check (B z = 2.08), which illustrates R23.
- Next step (new session): the submission notebook (Parts 1–3, R12 CSV, R16), Czech
  translation, ai_usage, final public-repo check.

## 2026-12-24 — Session 6: submission notebook
- Tool / AI: Claude Code (Opus 5.6) in VS Code
- Goal: condense Parts 1–3 into one self-contained notebook for the reviewers.
- Done: `submission/ad_auctions.py` (paired `.ipynb`, HTML copy and zip are git-ignored). One
  auction function covers Parts 1 and 2; it doesn't import `seznam_mlr`.
- Checks: the inlined function equals the tested package function on train for reserves 0, 1.3
  and 4; the notebook from the zip reruns in a clean folder with identical outputs; 46 tests pass.
- Results: same answers as N02–N04. Differences by design: CV uses 5 repeats and a smaller GBM
  grid (GBM log-loss 0.643); model errors on all ads use the full fit (29 changed winners).
- Decisions (user): English, no Czech translation; no mention of AI use and no repo link in the
  submission; cuts as proposed (Part 1 reserve price, M1, M4, M6, reweighting, nested CV).
- Open items: none new; R24 decided.
- Next step (proposed): the user reviews the notebook, then sends the zip.

## 2026-12-26 — Session 7: submission notebook revised after user feedback
- Tool / AI: Claude Code (Opus 5.6) in VS Code
- Goal: apply the user's section-by-section feedback to `submission/ad_auctions.py`.
- Done: data exploration at the start; tie mechanism with 1,000 random draws; minimum price study
  back in 1.3; random samples covering every case; each statistical test named with its reason;
  Ljung-Box, Kruskal-Wallis and autocorrelation in 1.6; steps to the prob formula in 2.1; first and
  second bidder in 2.4; 11 candidate models and likelihood-ratio tests in 3.1; production error split
  into A (CV, main), B (evening), C (bootstrap); 3.2.1 and 3.2.2 as in the assignment, with
  predictions compared with the formula. The user's direct edits of the `.ipynb` were merged.
- Results (all from the executed submission notebook): earlier answers unchanged. New: minimum price
  r = 4 gives +0.96 % also out of sample (per click r = 1.3: +0.86 %, out of sample +0.75 %); time
  adds nothing to feature_2 (p = 0.76), feature_1 nothing significant to the bidder (p = 0.17).
- Checks: inlined auction function = package function; zip reruns in a clean folder with
  identical outputs; 46 tests pass.
- Decisions (user): keep bidder + feature_2 (R25); full minimum price study in 1.3, short in 2.5.
- Next step (proposed): user review, commit, send the zip.

## 2026-12-26 — Session 7, continued: final rebuild and Czech report
- Tool / AI: Claude Code (Opus 5.6) in VS Code
- Done: the user's removal of "What I found most interesting" carried over to
  `submission/ad_auctions.py`; notebook, HTML and zip rebuilt. New `submission/ad_auctions_cz.md`:
  Czech report with the same sections, tables and results, without code; plots in
  `submission/figures/` are taken from the executed notebook (English labels, Czech captions).
- Checks: the rebuilt notebook has the same results as before; every number in the Czech report was
  compared with the executed notebook.
- Decisions (user): add a Czech version, and include it in the zip as a PDF.
- PDF build: `pandoc -f gfm+tex_math_dollars -t html5 -s --mathml --embed-resources
  -c ad_auctions_cz.css ad_auctions_cz.md` to HTML, then printed with headless Chromium. The PDF is
  git-ignored like the other build outputs.
- Next step (proposed): the user reads the Czech PDF and sends the zip.

### Session 7, closing
- Done: `README.md` (results, repo layout, how to run, how AI was used); `docs/ai_usage.md` completed
  for sessions 5–7 (the generated token table is not refreshed: later transcripts overlap).
- Next step (user): read the Czech PDF, send the zip, prepare for the interview.
