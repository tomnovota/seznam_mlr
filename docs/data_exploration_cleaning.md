# Data exploration and cleaning — findings, shortcomings, decisions

Sources: every number comes from the executed notebooks
[`notebooks/00_explore_bids.py`](../notebooks/00_explore_bids.py) (cited as **N00 §n**) and
[`notebooks/01_explore_features.py`](../notebooks/01_explore_features.py) (**N01 §n**). Regenerate
them with `uv run jupytext --sync --execute notebooks/<name>.py`. The load, reshape and join code
lives in [`src/seznam_mlr/data.py`](../src/seznam_mlr/data.py) and is tested in
[`tests/test_data.py`](../tests/test_data.py).

Status: 2026-12-23, session 2. Open questions are tracked in [`review_log.md`](review_log.md) (R‑numbers).

---

## 1. Inputs at a glance

| File | Rows | Key | Columns | Time span (2022-01-01) |
|---|---|---|---|---|
| `bids_train.csv` | 1,000 auctions | `auction_id` 100–1099 | time, auction_id, A, B, C | 02:10:56 – 23:59:00 |
| `bids_test.csv` | 100 auctions | `auction_id` 0–99 | same | 00:00:00 – 02:09:37 |
| `features_train.csv` | 2,641 | (auction_id, bidder_id) | time, feature_1, feature_2, prob, click | as bids_train |
| `features_test.csv` | 265 | (auction_id, bidder_id) | time, feature_1, feature_2, click (**no prob**) | as bids_test |

(N00 §1, N01 §1)

## 2. Integrity checks (all passed)

Every check below runs as code: in `seznam_mlr.data` (it raises on failure) or as an assertion in
the notebooks.

- Unique keys: `auction_id` in bids; (auction_id, bidder_id) in features.
- Columns as expected; bidder ids only A/B/C; no missing values in features.
- Bids > 0, and every auction has at least one bid. `click` ∈ {0, 1}, `prob` ∈ [0, 1].
- `auction_id` is contiguous and ordered by time. Auctions run every 78–79 s (mean 78.56 s) in both
  splits (N00 §1).
- **bids × features join is exactly 1:1**: 2,641 = 2,641 rows in train and 265 = 265 in test, with
  no unmatched rows and the same auction time in both files (N01 §6).

## 3. Findings: bids (N00)

| # | Finding | Numbers | Source |
|---|---|---|---|
| B1 | **The test period comes before train.** One continuous day split at 02:10: test = the first 100 auctions, train = the next 1,000. | gap 79 s between the last test and the first train auction | N00 §1 |
| B2 | Missing bid = the bidder didn't take part. | missing A 88, B 161, C 110 (train); 683 auctions with all three, 275 with two, **42 with one** | N00 §2 |
| B3 | **B's absences are not random**: B skips cheap auctions. A's and C's absences look random. | the others' median bid when B is missing is 10.5 vs 15.0 when present (Mann-Whitney p = 1.5e-8); B's participation rises from 0.75 to 0.94 across quintiles of the A/C bid level; A and C p ≥ 0.43 | N00 §2 |
| B4 | Participation doesn't depend on the hour. | chi² p ≥ 0.28 for each bidder | N00 §2 |
| B5 | Bids are **positive whole numbers**, right-skewed, and roughly **log-normal**. | skew 2.2–2.5; skew of log(bid) −0.05 to −0.03; range 1–122 | N00 §3 |
| B6 | The three bidders' marginal bid distributions are indistinguishable. | pairwise KS p ≥ 0.59 | N00 §3 |
| B7 | Large bids are a natural tail, not errors. | 8 bids above the log-scale Tukey fence (≈100), spread over A/B/C and over the day; two auctions with two bids > 100 | N00 §3 |
| B8 | **Strong common auction-level value**: bids in one auction move together. | Spearman 0.85–0.89 between bidders | N00 §4 |
| B9 | No trend over the day. | \|Spearman(bid, time)\| ≤ 0.075 | N00 §5 |
| B10 | **Ties at the top bid are frequent** (a consequence of B5). | train 108 auctions (97 two-way, 11 three-way), 11 % of auctions with ≥ 2 bidders; test 16 | N00 §6 |
| B11 | Test bids look like train bids (no shift). | per-bidder KS p ≥ 0.23 (whole train), ≥ 0.29 (first 2 h of train); same participation rates | N00 §7 |

## 4. Findings: features (N01)

| # | Finding | Numbers | Source |
|---|---|---|---|
| F1 | `feature_2` is a property of the **auction** (constant within it) and follows a smooth **daily curve** peaking at noon. | within-auction range 0; 2.10 (02h) → 2.25 (12h) → 2.02 (23h); quadratic in hour R² = 0.979; lag-1 autocorrelation 0.979 | N01 §2 |
| F2 | `feature_1` is a **per-bidder level + Gaussian-looking noise**, stable over time. | means A 1.00, B 2.00, C 1.50, std ≈ 0.10; bidder explains R² = 0.943; \|ρ\| with time and feature_2 < 0.05; Shapiro p ≥ 0.12 | N01 §3 |
| F3 | feature_1 is unrelated to the bid. | \|Spearman\| ≤ 0.043, p ≥ 0.2 | N01 §3 |
| F4 | **`prob` is almost exactly a logistic function** of feature_1, feature_2 and the bidder. | logit(prob) ~ f1 + f2 + bidder: R² = 0.9987 (resid. std 0.017); without bidder R² = 0.782; feature_2 coefficient ≈ 4.0; prob doesn't depend on the bid (\|ρ\| ≤ 0.02) | N01 §4 |
| F4′ | **Refined in Part 2.1: `prob` is an exact formula**, σ(−10 + 4·feature_2 + w·feature_1) with w = A 0.2, B 0.5, C 0.1. There is no separate bidder effect: the bidder dummies in F4 stood in for the per-bidder weight of feature_1. | max \|prob − formula\| = 3e-16 | N03 §2.1.2 (R10, R16) |
| F5 | At most one click per auction (only the displayed ad can be clicked). | train 380 auctions with 1 click, 620 with 0; test 28 / 72 | N01 §5 |
| F6 | **Clicks go to the top online bid (bid × prob)**, not the top raw bid: the data were produced by online allocation. | 380 / 380 clicks on the top online bid, 192 / 380 on the top raw bid; no ties in the online bid | N01 §6 |
| F7 | **`prob` is well calibrated on the displayed ads.** | mean prob 0.378 vs click rate 0.380; per bidder A 0.255/0.252, B 0.430/0.435, C 0.253/0.247 (all within the 95 % CI) | N01 §6 |
| F8 | Test clicks: 28, mostly B; only 13 of 28 on the top raw bid. The click rate per row is lower than in train. | 26 B, 2 A; 0.106 vs 0.144 | N01 §5–6 |
| F9 | **The test features are ×10 the train scale.** | see §5 | N01 §7 |

Working hypotheses for Part 2.1, still to be argued there: feature_2 is a time-of-day / traffic
context factor; feature_1 is an ad quality or relevance score. **Update (N03 §2.1):** both
confirmed as readings of the data. feature_2 is an impression/context factor whose effect on clicks
is also confirmed by the real clicks. feature_1 is an ad-quality signal with an advertiser-specific
weight, so feature_1 alone is not comparable across advertisers. The exact formula (F4′) suggests
simulated data.

## 5. The test feature scale (×10): evidence (R6)

**Timeline:** one day, 2022-01-01. **Test 00:00–02:09, then train 02:10–23:59.** The only point
where the two files are neighbours in real time is 02:09 → 02:10. The checks below are ordered by
strength, and the assumption each one needs is stated.

| # | Check | Assumption | Result |
|---|---|---|---|
| 1 | feature_1 median ratio test/train per bidder | none (feature_1 has no time pattern, F2) | A 10.20, B 10.10, C 9.98 |
| 2 | feature_1 KS test vs train, raw / test ÷ 10 | none | raw p < 1e-119; ÷10 p = 0.33 / 0.24 / 0.79: **indistinguishable** |
| 3 | feature_2 at the **real boundary 02:09 → 02:10**: fit a local line on one side, extrapolate it to the other, estimate k | the curve is locally linear within ±30–90 min | **k = 9.98–10.06** for every window (30/45/60/90 min) and both directions; local slopes agree (train 0.035–0.048 /h, test÷10 0.027–0.041 /h) |
| 4 | feature_2 single-step jump at 02:10 (÷10) | none | −0.030 ≈ 2× the typical step std (0.0136); 2.7 % of train steps are larger. Raw jump −18.8 |
| 5 | feature_2 scale k vs a 24 h periodic (Fourier) fit to train | **the same daily cycle every day** (unverifiable with one day) | K = 1: 9.81, K = 2: 9.93, K = 3: 9.98 |
| 6 | 23:47–23:59 (train end) vs 00:00–00:12 (test start), **24 h apart, not neighbours** | **the same daily cycle every day** | 2.0022 vs 1.9999 after ÷10 |
| — | Consequence of using the raw scale | — | train feature_1 max 2.35 vs test min 7.03: raw test is far outside the training range |

The ratio of means for feature_2 (9.37) is misleading on its own, because the test lies at the
night-time low of the daily curve. Checks 5–6 only **support** checks 1–4, because their
assumption can't be tested on one day of data.

**Which side to rescale.** Nothing in the data says which scale is "true"; consistency is what
matters. Test is mapped to train units (÷10), not train ×10, because: (a) a model in production
receives new data converted into its training schema, (b) train is the reference (10× the data,
the only split with `prob`, and the scale Part 2.1 interprets), (c) all reported training numbers
stay as they are. Plain logistic regression and tree models give identical predictions either way.
Regularised or distance-based models don't, unless standardised, and a scaler fitted on train
needs the test in train units anyway.

**Conclusion:** the evidence strongly supports test = train × 10, probably a unit or export error,
or a deliberate trap. The decision was deferred to Part 3 and both versions prepared.

**Decided in Part 3 (2026-12-24, N04 §3.0.2): test ÷10.** An independent check with the recovered
formula (F4′): on ÷10 features all 28 test clicks fall on the top bid × prob ad (expected 27.2);
on raw features every prob is 1.0 and 15 clicks would fall on ads that couldn't be displayed.

## 6. Cleaning and preparation (what was done)

| Step | What | Why |
|---|---|---|
| Parse | `time` → datetime; `click` → int after checking that it is 0/1 | correct types |
| Remove | **nothing removed or changed** | no duplicates, invalid values or broken keys; large bids are a real tail (B7) |
| Missing bids | kept as "did not take part"; dropped when reshaping to long form | the assignment says not every bidder takes part; matches the features rows 1:1 |
| Reshape | bids wide → long (one row per auction × participating bidder) | the unit the features file and Part 2 use |
| Join | bids × features 1:1 on (auction_id, bidder_id), with a time-equality check | Part 2/3 input |
| Test scale | raw `feature_1/2` kept; `feature_1_div10`, `feature_2_div10` **added** | decided in Part 3: ÷10 (R6, N04 §3.0.2) |

Outputs (git-ignored, under `data/processed/`):

- `bids_train_long.csv` (2,641 rows), `bids_test_long.csv` (265).
- `joined_train.csv` (2,641 × 8: auction_id, time, bidder_id, bid, feature_1, feature_2, prob, click).
- `joined_test.csv` (265 × 9: as train without prob, plus the two `_div10` columns).

## 7. Decisions

| Decision | Made by | Status |
|---|---|---|
| Two paired notebooks (bids, features), each covering train + test | user | decided |
| Test scale: show the evidence now, keep both versions, decide in Part 3 | user | decided; ÷10 chosen in Part 3 (R6) |
| Load, reshape and join as tested functions in `seznam_mlr.data`; notebooks save processed CSVs | user | decided |
| No outlier removal; missing bid = not taking part | proposed by AI on the evidence of B2, B7; confirmed by user | decided (2026-12-24) |
| The cleaning stage takes no tie-break or single-bidder pricing decision | proposed by AI (method choices belong to Part 1); confirmed by user | decided (2026-12-24), R4/R7 |
| Single-bidder auctions (Part 1): price 0 as the main answer (no reserve price in the rules); revenue also reported without them; the 1.4 distribution fitted on auctions with ≥ 2 bidders, with zeros as a separate point mass | user | decided (R4) |

## 8. Shortcomings and limitations

- **The test period precedes train and covers only the night (00:00–02:10).** It is a different
  part of the daily cycle (lower feature_2, lower click rate), so test error may differ from error
  in a typical period. It is also "past", not "future" (R1).
- **The sample is small**: 1,000 train auctions, 380 clicks; 100 test auctions, 28 clicks. Test
  metrics (e.g. log-loss, revenue) will have wide confidence intervals.
- **Selection bias in `click`**: labels exist only for the ads displayed by `prob`-based allocation
  (F6). Losers' click = 0 is structural, not behavioural (R3, R8). Calibration of `prob` (F7) is
  verified only on the displayed ads.
- **B's participation is selective** (B3): B's observed bids come from more valuable auctions, so
  per-bidder averages are not directly comparable (relevant to "willingness to pay", Part 1.5).
- **Integer bids → many ties** (B10). The assignment doesn't define winner or price under ties, or
  the price with a single bidder (R4, R7).
- **The ×10 scale is inferred, not confirmed** (R6). It could be asked of HR. The submission must
  state the assumption.
- The factor interpretations (F1, F2) are hypotheses from the data only. No documentation exists.
- Several statistical tests were run for description; p-values are not multiplicity-corrected and
  serve as orientation, not confirmatory evidence.
