# Review log

Open questions, uncertainties and possible traps for the user to review.
The AI adds entries; the user decides and sets the status.

**Status:** `open` (needs review) · `decided` (record the decision) · `dropped` (not relevant)

Template:

```
### R<n> — <short title>
- Status: open
- Raised: YYYY-MM-DD, <session / step>
- Where: <assignment part / file / notebook>
- Observation: <what was seen, with numbers and their source>
- Why it matters: <...>
- Options: <...>
- Decision: <filled in by the user>
```

---

### R1 — Test period comes *before* the training period
- Status: decided
- Raised: 2026-12-22, setup session (ad-hoc pandas check, to be reproduced in a notebook)
- Where: Part 3; `bids_train.csv` vs `bids_test.csv`
- Observation: train timestamps span 2022-01-01 02:10:56 – 23:59:00; test spans
  2022-01-01 00:00:00 – 02:09:37 (auction_id 0–99 vs 100–1099).
- Why it matters: "What error can be expected in production?" Evaluation on the test set means
  predicting the *past*. A validation scheme that respects time may also be needed.
- Options: random CV only / time-based split / both, with a discussion.
- Update 2026-12-23 (N02 §1.6): test + train auctions sit on a regular clock, gaps 78–79 s (mean
  78.56 s), matching 1,100 auctions over 24 h (78.55 s). Supports one continuous, simulated day
  with test = 00:00–02:09. Prices show no trend over the train day (Spearman with time 0.017,
  p = 0.59), which matters for whether the "past" test period is representative.
- Decision: (user, 2026-12-24, session 5) random 5-fold CV ×20 plus 5 contiguous time blocks; the test period is used as a held-out check. Result (N04 §3.1.2, §3.1.6): time blocks only slightly worse (excess log-loss 0.007 vs 0.004 for the chosen model); on test the model matches the formula (0.574 vs 0.576).

### R2 — `features_test.csv` contains a `click` column
- Status: decided
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 3.2; translator note T7
- Observation: the assignment says the test data come "without estimated click probabilities". The
  `prob` column is indeed missing, but `click` is present (265 rows, mean 0.1057, against 0.1439 in
  train).
- Why it matters: it can be used to evaluate the model and to compare expected with realized
  revenue. It must **not** be used as a feature (leakage).
- Options: ignore it / use it for evaluation only, stated explicitly.
- Decision: (user, 2026-12-24, session 5) evaluation only, never a feature. Used in N04 §3.0.2 (scale check) and §3.1.6 (held-out period).

### R3 — `click` depends on winning the auction
- Status: decided
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 2 intro, Part 3.1
- Observation: per the text, losers always have click = 0. In train, 620 auctions have 0 clicks and
  380 have exactly 1.
- Why it matters: a model trained on all rows mixes "did it win" with "would it be clicked if
  shown". The quantity the auction needs is the click probability *given display*.
- Options: train on winners only / all rows with a win indicator / something else. Also: winners
  were chosen using `prob`, which may cause selection bias.
- Decision: (user, 2026-12-24, session 5) train on the 1,000 displayed ads only (380 clicks); prob used only to identify them. See R18 for the selection question.

### R4 — Missing bids mean the bidder didn't take part
- Status: decided
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 1
- Observation: NaN counts in train are A 88, B 161, C 110. The (auction, bidder) pairs with a bid
  match `features_train.csv` exactly (2,641 = 2,641 after the join).
- Why it matters: second price and the win share depend on this. Auctions with a single bidder
  have no second bid, so their price is undefined; a reserve price may be needed.
- Options: to be decided once the counts of single-bidder auctions and ties are computed.
- Update 2026-12-23 (session 2): train has 42 single-bidder auctions (A 16, B 9, C 17) and test 5.
  The lone bid has median 13 (range 3–66), so these are not worthless slots. No reserve price is
  visible: bids of 1 (2×) and 2 (22×) exist (ad-hoc check, session 2).
- Seznam's perspective (background, auction theory): a real publisher would not give the slot away.
  It sets a **reserve (floor) price r**: the winner pays max(second bid, r), and bids below r lose
  (the slot then goes to a fallback such as a house ad or backfill network). With one bidder the
  price is r. Myerson: for independent, regular values the revenue-optimal reserve solves
  r − (1 − F(r))/f(r) = seller's own value, and it doesn't depend on the number of bidders. A
  reserve also raises prices in multi-bidder auctions where the second bid < r. If set too high,
  slots go unsold and advertisers may leave. Here, bids within an auction are strongly correlated
  (Spearman 0.85–0.89), so the independent-values theory is only approximate.
- Decision (user, 2026-12-23): main answer **price = 0** (rules as written, no reserve); also report
  revenue without these auctions. For 1.4, fit the distribution on auctions with ≥ 2 bidders and
  describe the zeros as a separate point mass. Open option: a short "what if Seznam had a reserve
  price r" note or sensitivity (revenue vs r), to show the seller's view.
- Decision (user, 2026-12-23): **include** the reserve-price what-if in the submission (Part 1.3:
  revenue as a function of r, Seznam's view; caveat that bids are correlated, so Myerson is only
  approximate).
- Result 2026-12-23 (N02 §1.3): revenue 16,165 at r = 0; best in-sample r = 4 (16,320, +0.96 %);
  below the r = 0 level from r = 7. At r = 2 the gain is exactly 84 = 42 single-bidder auctions ×
  2. At r = 4 the whole net gain comes from single-bidder auctions (+160); auctions with ≥ 2
  bidders net −5 (gain +25, loss −30). Assumes bids don't react to r and the seller values an unsold slot at 0.
- Note for the user: "revenue without single-bidder auctions" equals the total (they pay 0), so
  the informative variant is the mean price per auction (16.17 over all vs 16.87 over the 958).

### R5 — `feature_2` is constant within an auction
- Status: decided
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 2.1
- Observation: `feature_2` has a single unique value per auction_id; `feature_1` varies by bidder.
- Why it matters: it hints that feature_2 is a context or page factor and feature_1 is an
  ad-specific factor. To be investigated, not assumed.
- Result 2026-12-23 (N03 §2.1): confirmed and interpreted. feature_2 = an impression/context
  factor (auction explains 100 % of its variance, unrelated to bids); feature_1 = an ad-quality
  signal (bidder explains 94 %). See R16 for the exact prob formula.
- Decision (user, 2026-12-24): interpretation accepted as written in N03 §2.1.

### R6 — Test features are on a ~10× larger scale than train (possible trap)
- Status: decided
- Raised: 2026-12-23, session 2 initial scan (ad-hoc `uv run python` check, to be reproduced in a notebook)
- Where: Part 3.2; `features_train.csv` vs `features_test.csv`
- Observation: test/train ratio of means is 10.03 for `feature_1` (std ratio 9.98; per bidder
  A 10.13, B 10.06, C 9.97) and 9.37 for `feature_2`. feature_2 follows a smooth daily curve in
  train (hourly mean 2.10 at 02h, up to 2.25 at 12h, down to 2.02 at 23h). The test covers only
  00:00–02:09, so its lower level (≈2.04 after ÷10) fits that curve. Test auction 99 has
  20.885 (→ 2.089 after ÷10); train auction 100 has 2.059, so the series is continuous across the
  boundary.
- Why it matters: a model fitted on train and applied to the raw test features would extrapolate
  far outside the training range and give nonsense probabilities and revenue.
- Options: rescale the test features ÷10 (justified by the evidence above, stated openly) / ask HR /
  use features that don't depend on scale. Before deciding, check the distribution shapes after
  rescaling (e.g. a KS test per bidder).
- Update 2026-12-23 (N01 §7): after ÷10, feature_1 per bidder matches train (KS p = 0.33 / 0.24 /
  0.79; raw p < 1e-119). The feature_2 scale fitted against a 24 h periodic curve is 9.81 / 9.93 /
  9.98 for K = 1 / 2 / 3. At midnight, train end 2.0022 vs test start ÷10 1.9999. Summary in
  `data_exploration_cleaning.md` §5.
- Update 2026-12-23 (user question): the 23:59 ↔ 00:00 comparison is **not** a real-time neighbour
  (24 h apart; test precedes train). It and the Fourier fit only hold if the daily cycle repeats,
  which can't be verified on one day. Added an assumption-free check at the real boundary
  02:09 → 02:10 (local line, both directions, 30–90 min windows): k = 9.98–10.06 (N01 §7, Check A).
  Rescale direction: test ÷10, not train ×10, by convention. Reasons in
  `data_exploration_cleaning.md` §5.
- Decision (partial, user): keep both versions in `joined_test.csv` (`*_div10` columns) and decide
  in Part 3.
- Result 2026-12-24 (N04 §3.0.2, conditional on the train formula also generating test): raw
  features give prob = 1.0 for every test row; 16 auctions tie at the top, and 15 of the 28 test
  clicks fall on ads that can't have been displayed. ÷10: all 28 clicks on the top bid × prob ad,
  no ties, expected clicks 27.2 vs 28 observed. Raw and ÷10 rank a different ad first in 57 of
  100 auctions. Strong evidence for ÷10.
- Decision: (user, 2026-12-24, session 5) test features ÷10, confirmed by the formula check (N04 §3.0.2).

### R7 — Ties at the top bid
- Status: decided
- Raised: 2026-12-23, session 2 initial scan (ad-hoc check)
- Where: Part 1.1–1.3
- Observation: bids are integers (train 1–122). 108 of the 1,000 train auctions (test: 16 of 100)
  have two or more bidders tied at the highest bid. There are 42 single-bidder auctions in train
  and 5 in test.
- Why it matters: the winner is undefined under a tie, which changes the win shares. The price is
  unaffected (it equals the tied bid). Single-bidder auctions have no second bid.
- Options: split wins fractionally (1/k each) / random tie-break with a seed / report the ties as a
  separate category. For single bidders: price 0, the reserve, or exclusion from the price
  distribution.
- Discussion 2026-12-23 (session 2):
  - **The data don't say who won a tied auction.** The bids file has only bids. (The clicks in
    `features_train` follow online allocation, not the raw bid, so they can't settle Part 1 ties.)
  - **What the winner is needed for:** only **1.1** (win shares) and the **2.3** comparison. Price
    (1.2), revenue (1.3), distribution (1.4) and price over time (1.6) are unaffected: in a tie the
    price equals the tied bid, whoever wins. 1.5 doesn't use winners.
  - Size: 108 of 1,000 auctions, so up to 10.8 percentage points of win share depend on the rule.
    Ties involve A 86×, B 63×, C 78×.
  - Methods and risks:
    - (a) **Fractional 1/k:** deterministic; equals the expected share under a fair random tie-break;
      the shares sum to 100 %. Risk: non-integer "wins" (e.g. 412.5); implicitly assumes a fair
      coin.
    - (b) **Random tie-break with a seed:** realistic (one winner per auction). Risk: the answer
      depends on the seed. Mitigate by reporting the mean ± sd over many seeds; the mean equals (a).
    - (c) **Naive first-in-column (`idxmax`):** the hidden trap. It would silently give A all 86 ties
      it is part of and B the other 22, with C winning none (ad-hoc check). A systematic bias
      towards A.
    - (d) **Tie-break by quality (`prob`, Part 2 data):** what ad systems do in practice. Risk:
      mixes Part 2 information into Part 1, which says to use the bids file.
    - (e) **"Tie / no winner" category:** honest, but the shares then don't sum to 100 %, and it
      bends the assignment's definition (wins / all auctions).
  - Recommendation: (a) as the main answer + (b) as a robustness check (mean ± sd) + a sentence on (c).
- Decision (user, 2026-12-23): **(a) fractional 1/k as the main answer**, (b) seeded random
  tie-break as a robustness check (mean ± sd over seeds), and a note on the (c) `idxmax` trap.
- Result 2026-12-23 (N02 §1.1): win % A 35.8, B 26.2, C 38.0. Random tie-break over 1,000 seeds:
  same means within 0.02 pp, sd 0.39–0.48 pp; C > A in 997 seeds (A = C once, A > C twice), B
  last in all. `idxmax` gives A 40.3, B 25.4, C 34.3: A and C swap.

### R8 — Clicks in train go only to the online-bid winner
- Status: decided
- Raised: 2026-12-23, session 2 initial scan (ad-hoc check)
- Where: Part 2, Part 3
- Observation: all 380 clicked rows in train are the top `bid × prob` in their auction. Only 192
  of them are also the top raw bid.
- Why it matters: this confirms that the data were generated with online (bid × prob) allocation
  using `prob`. Part 2 revenue can therefore be "realized" (price × click) or "expected"
  (price × prob). Displayed ads were selected by `prob`, so the training labels are only observed
  for those ads (selection bias, see R3).
- Decision: (user, 2026-12-24, session 5) used to define the labelled rows (R3). No further action.

### R9 — B's participation is selective (skips cheap auctions)
- Status: decided
- Raised: 2026-12-23, session 2 (N00 §2)
- Where: Part 1.5 (willingness to pay), Part 1.1 (win shares)
- Observation: when B is missing, A and C bid lower (the others' median 10.5 vs 15.0, Mann-Whitney
  p = 1.5e-8). B's participation rises from 0.754 to 0.944 across quintiles of the mean A/C bid. A's
  and C's absences look random (p ≥ 0.43).
- Why it matters: per-bidder bid averages compare different sets of auctions. B's bids come from
  more valuable auctions, yet B's marginal bid distribution matches A's and C's (KS p ≥ 0.59). That
  suggests B bids *lower* than the others within the same auction, which needs a paired check.
- Options for 1.5: compare within the same auctions (paired / ranks / a mixed model with an auction
  effect) / plain per-bidder averages, with this caveat stated.
- Clarification 2026-12-23 (user question): 1.5 asks for **one ranking of the bidders overall**
  (who has the highest WTP, who the lowest), not a winner per auction. Background: in a
  second-price auction, bidding one's true value is a dominant strategy (Vickrey), so **bid ≈
  valuation = willingness to pay**. Prices paid are set by the *other* bidders, and win rates
  depend on participation, so neither measures WTP. The "within the same auction" comparison is
  only the *method* that removes the "B shops only in expensive auctions" bias. The output is still
  one number per bidder. Candidate measures (none computed yet):
  - mean/median bid on the 683 auctions where all three bid;
  - pairwise "share of shared auctions where X bids more than Y";
  - regression log(bid) ~ auction fixed effect + bidder effect, which gives "X bids p % more than Y
    in the same auction".
  Report the naive per-bidder means too (A 17.66, B 17.86, C 18.22; N00 §3), with the caveat.
- Decision (user, 2026-12-23): main measure = log(bid) ~ auction FE + bidder, clustered by
  auction; checks = level model, all-three auctions, pairwise; naive means for contrast.
- Result 2026-12-23 (N02 §1.5): within the same auction B bids −5.0 % vs A (95 % CI −8.1, −1.9)
  and C bids +7.7 % more than B (CI 4.2, 11.2); C vs A +2.2 % (CI −0.8, 5.4; p = 0.15). The level
  model, the 683 all-three auctions (mean rank C 1.91, A 1.97, B 2.12) and the pairwise checks
  agree. **B lowest; C highest but not significantly above A.** The naive means rank B second:
  the selection effect reverses B and A. B's gap is near zero in the cheapest quintile (−0.8 %)
  and −2.6 % to −5.7 % in Q2–Q5.
- Open angles for the user to judge:
  - bid = WTP assumes truthful bidding (dominant in one-shot second price; budgets or pacing could
    break it);
  - the within-auction comparison conditions on taking part; reading B's absence as low WTP
    points the same way;
  - if bids are per click (usual in ads, and Part 2's bid × prob suggests it), this ranks WTP per
    click, not per impression.

### R10 — `prob` ≈ a logistic function of feature_1, feature_2, bidder; calibrated on displayed ads
- Status: decided
- Raised: 2026-12-23, session 2 (N01 §4, §6)
- Where: Part 2.1, Part 3.1
- Observation: logit(prob) ~ f1 + f2 + bidder dummies gives R² = 0.9987 (without the bidder,
  0.782). On the displayed ads, mean prob 0.378 vs click rate 0.380, and it matches per bidder.
- Why it matters: (a) the bidder carries information beyond feature_1, so whether the bidder id is
  a legitimate feature in Part 3 is a design question (it is fine with only 3 fixed advertisers,
  but it doesn't generalize to new ones). (b) `prob` is a strong reference model: our model should
  be compared with it on the same displayed rows. (c) We could even fit the click model to imitate
  `prob`, but the assignment asks for `click` as the target.
- Update 2026-12-23 (N03 §2.1.2): **refined**. There is no separate bidder effect: prob is exactly
  σ(−10 + 4·f2 + w_bidder·f1) with w = A 0.2, B 0.5, C 0.1. The common-slope model's bidder
  dummies (B +0.53, C −0.19) were the per-bidder f1 weight in disguise. The wording of F4 in
  `data_exploration_cleaning.md` ("the bidder adds an effect beyond feature_1") is superseded;
  see R16.
- Decision: (user, 2026-12-24, session 5) bidder is a feature (3 fixed advertisers; caveat: no value for a new one). The chosen model is bidder + feature_2 (N04 §3.1.3, R20).

### R11 — Part 1 "winners" are not the ads that were actually displayed
- Status: decided
- Raised: 2026-12-23, session 2 (N01 §6)
- Where: Part 1 intro vs Part 2
- Observation: Part 1 calls the data "records of past auctions" won by the highest bid. The same
  auctions in `features_train` show that the displayed (clickable) ad was the top **online** bid in
  all 380 clicked auctions; only 192 of those were also the top raw bid.
- Why it matters: Part 1 is a stylised, bid-only view; the "real" historical allocation is Part 2's.
  Most likely intended as a didactic contrast (2.3 asks how the shares change), not a contradiction.
  Worth one sentence in the submission, so the interviewers see it was noticed.
- 2026-12-23: a note is in N02 (result 1.1). Please confirm the wording.
- Update 2026-12-24 (N03 §2.3): quantified. The displayed ad (= online winner, 380/380 clicks)
  differs from the Part 1 winner in 453 of 1,000 auctions; online shares B 70.3 / A 15.5 / C 14.2 %
  vs Part 1 26.2 / 35.8 / 38.0 %. The N02 note could cite these numbers.
- Update 2026-12-24: the N02 note (result 1.1) now cites these numbers, and a framing note at the
  top of N02 explains the stylised reading of Part 1. **For user review:** both wordings.
- Decision (user, 2026-12-24): wording approved; Part 1 answers by its stated rules, with notes
  where the per-click reality changes the meaning.

### R12 — Show all 1,000 per-auction prices in the submission (1.2)?
- Status: decided
- Raised: 2026-12-23, session 3 (Part 1 wrap-up)
- Where: Part 1.2; `notebooks/02_part1_auctions.py`; submission notebook
- Observation: 1.2 asks for the price in *each* auction. N02 shows a summary, three example
  auctions, and saves all prices to `data/processed/part1_prices.csv` (git-ignored). The public
  repo rule forbids long raw dumps in committed notebooks, but the submission zip is private.
- Options: (a) in the submission notebook, print the full price table (or a scrollable
  `to_string`) and also attach a CSV in the zip; (b) summary + CSV only; (c) summary + per-auction
  plot (1.6 already plots every price).
- Recommendation: (a) for the zip, keep the summary in the public repo version.
- Decision: (user, 2026-12-24, session 5) write all per-auction prices to a CSV shipped in the zip; the notebook refers to it and shows a part of it.

### R13 — Bid units: per click (Part 2) vs per auction (Part 1)
- Status: decided
- Raised: 2026-12-23, session 4 (Part 2 kickoff, reading the text; nothing computed)
- Where: Part 1.3 vs Part 2.5
- Observation: Part 2 says advertisers pay only on a click, and ranks by bid × prob. So the bid is
  a price **per click** (CPC). Part 1 treats the same bids as a payment per auction.
- Why it matters: the Part 1 revenue (16,165) and the Part 2 revenue are in different units
  (per-impression vs per-click charging). Comparing them directly would be a mistake. Part 1 is
  best read as a stylised model where every displayed ad pays.
- Options: state the difference and don't compare the totals / compare only on a like-for-like
  basis (e.g. Part 2 expected revenue vs Part 1 with prices × prob).
- Result 2026-12-24 (N03 §2.5): stated as not comparable. Like-for-like (per-click charging,
  expected under prob): bid-only ranking 4,881.98 vs online 4,643.44 (−4.9 %), but expected clicks
  298.2 vs 377.7 (+27 %). Rests on prob being right for non-displayed ads (not checkable from
  clicks). Worth discussing in the interview: quality ranking trades short-term revenue for clicks.
- Decision (user, 2026-12-24): note the units difference (like-for-like comparison added as above).
- Decision:

### R14 — Online price: reading of "second-ranked" and the edge cases
- Status: decided
- Raised: 2026-12-23, session 4 (Part 2 kickoff; nothing computed)
- Where: Part 2.4; translator note T5
- Observation: the rule is price per click = p.p.₂ / p.p.₁ × bid₂ = (online bid₂) / p.p.₁, with
  "first/second" read as the ranking by online bid. Only under that reading does the price stay
  ≤ the winner's bid and is the winner's own bid irrelevant (which the text points out). The text
  doesn't cover a single bidder (no second-ranked) or ties in the online bid (N01 §6 found none in
  train).
- Options: single bidder → price 0 per click, consistent with R4 (main) / mention a reserve.
- Decision (user, 2026-12-24): main answer price 0 per click (as R4); realized revenue main,
  expected as a check (R15); note on units (R13).
- Open (user question, 2026-12-24): also show how the seller could monetise single-bidder
  auctions? Ad-hoc scale (session 4, to be reproduced in N03): 42 single-bidder auctions, 13 of
  them clicked; charging those 13 winners their full bid would bring 233, the absolute ceiling.
  Options: (a) a reserve per click r (as Part 1), (b) a reserve on the score bid × prob (a
  quality-weighted floor: price per click = max(score₂, r) / prob₁; low-quality ads need a higher
  bid), (c) charge only single-bidder auctions (non-standard, not recommended). A score reserve (b)
  never changes *which* ad wins, only the price or unsold, so realized revenue stays computable
  from the observed clicks (assuming bids don't react to r and clicks don't depend on the price).
  A per-click reserve (a) can exclude the top-score ad (bid < r) and hand the slot to another ad,
  whose click was never observed: only expected revenue is then available.
  Recommendation: (b) as a short what-if after 2.5, revenue vs r with in-sample caveat.
- Decision (user, 2026-12-24): (b) as a what-if after 2.5.
- Result 2026-12-24 (N03 what-if): ceiling 233 realized / 178 expected. Best in-sample r = 1.3:
  expected +0.86 % (realized +1.16 %), single-bidder +50.7, ≥ 2 bidders −10.9, 37 unsold; below
  the r = 0 level from r = 2.3.

### R15 — Part 2.5 revenue: realized or expected?
- Status: decided
- Raised: 2026-12-23, session 4 (Part 2 kickoff; nothing computed)
- Where: Part 2.5; translator note T6
- Observation: the winner pays only when clicked, and the data hold the actual clicks. Realized
  revenue = Σ price × click. Expected revenue = Σ price × prob₁, which equals Σ (second-highest
  online bid). Observed clicks are valid here only because our computed winner is the ad that was
  actually displayed (380/380 clicks on the top online bid, N01 §6).
- Options: realized as the main answer (it is "the revenue from the auctions") + expected as a
  check with an uncertainty band / expected only.
- Decision (user, 2026-12-24): realized main, expected as a check.
- Result 2026-12-24 (N03 §2.5): realized 4,548.17 (380 clicks); expected 4,643.44; difference
  −0.38 sd (sd 248.5).
- Decision:

### R16 — `prob` is an exact, round formula: the data look simulated
- Status: decided
- Raised: 2026-12-23, session 4 (N03 §2.1.2)
- Where: Part 2.1, Part 3
- Observation: logit(prob) = −10 + 4·feature_2 + w·feature_1 with w = A 0.2, B 0.5, C 0.1,
  exactly (max |prob − formula| 3e-16). On the displayed ads, with logit(prob) as an offset, the
  factors add nothing to explain clicks (LR p = 0.93), so clicks look like Bernoulli(prob) draws
  (limited power: 380 clicks; displayed sample only).
- Why it matters:
  - 2.1: the factor "meanings" are readings of a simulation. Say so instead of claiming a
    real-world identity. feature_1 alone isn't comparable across advertisers (C: higher f1 than A,
    lower effect).
  - Part 3: the true model is very likely logistic with a bidder × feature_1 interaction. A model
    on `click` can at best approach `prob`, which is the natural benchmark (its log-loss is close
    to the irreducible error). With 1,000 displayed ads, the per-bidder f1 slopes will be poorly
    identified. Whether to fit on all rows or only displayed ones is still R3.
  - R6: the formula gives another check of the test scale (raw ×10 features would push prob to
    ≈ 1). It is conditional on the same model producing the test data. To be done in Part 3.
  - The test file lacks `prob`, but the formula can **reproduce it** for the test auctions (after
    the R6 rescale). That gives a benchmark on test too, and lets us reconstruct which test ad
    was displayed (the online winner) and check it against the 28 test clicks: a strong,
    assumption-light check of both R6 and the formula. Raised 2026-12-24, not yet computed.
  - Part 3.1 "what error in production": if clicks are Bernoulli(prob), the irreducible log-loss
    is that of prob itself; our model's error = that + estimation error. Worth framing that way.
- Options: say openly in the submission that the formula was recovered (shows rigour) / only
  report "prob ≈ logistic" without the exact constants.
- Decision: (user, 2026-12-24, session 5) yes: state openly in the submission that the formula was recovered (Part 3 relies on it).

### R17 — Part 1.5 willingness to pay: per click vs per impression
- Status: decided
- Raised: 2026-12-24, session 4 (end-of-session review)
- Where: Part 1.5 (N02 §1.5) vs Part 2 (N03 §2.2)
- Observation: Part 2 confirms that bids are **per click** (the advertiser pays only on a click).
  N02 §1.5 ranks WTP per click: B lowest (−5.0 % vs A within the same auction), C highest (not
  significantly above A). Per **impression**, WTP = bid × prob, and B is far ahead: naive mean
  online bid B 7.71 vs A 4.50, C 4.50 (N03 §2.2; not yet a within-auction comparison).
- Why it matters: the answer to 1.5 flips with the unit. Part 1 itself treats the bid as a
  payment per auction (no clicks), so within Part 1's framing the per-click answer stands. But an
  interviewer may ask "who values the slot most?", and the per-impression answer is B.
- Options: (a) keep N02 as is (the caveat is already there, as "if"); (b) update the N02 §1.5
  caveat to state the per-impression ranking with numbers (optionally the same within-auction
  regression on log(bid × prob)); (c) only mention it in the interview.
- Recommendation: (b), a short addition, computed in N02 so it stays self-contained.
- Decision (user, 2026-12-24): (b), discussed in Part 1 itself, so it is clear that Part 1 was
  not followed blindly. Done together with a framing note at the top of N02 and notes in 1.1
  (R11) and 1.3 (R13).
- Result 2026-12-24 (N02 §1.5, per impression): same within-auction regression on log(bid × prob):
  B +60.7 % vs A (CI 55.5–66.0), C vs A −1.5 % (p = 0.32), C −38.7 % vs B. Per impression B is
  highest, A and C share the lowest place; per click (as asked) B lowest, C highest (≈ A).
  All-three auctions: mean bid × prob B 7.68, A 4.74, C 4.66. Wording approved by the user
  (2026-12-24): per click = the answer as asked, per impression = the second reading.

### R18 — Labels exist only for displayed ads: who is labelled, and does it bias the model?
- Status: decided
- Raised: 2026-12-24, session 5 (Part 3 kickoff, user question)
- Where: Part 3.1; N04 §3.0.1
- Observation: 1,000 labelled rows (the displayed ads), 380 clicks: B 703 rows / 306 clicks,
  A 155 / 39, C 142 / 35. Displayed rate per candidate: B 0.838, A 0.170, C 0.160. Within each
  bidder the displayed and the losing ads cover almost the same prob and feature_1 ranges (e.g. A
  displayed prob 0.144–0.330 vs lost 0.135–0.331), so selection mostly runs through the bid,
  not through the click features.
- Why it matters: background reasoning, not yet tested: the ads were chosen on bid and on
  f1, f2 and bidder, which are observed. So for a model with the right form, fitting on the
  displayed rows only is unbiased. The risks are (a) precision for A and C (≈ 35–39 clicks
  each), (b) shared parameters dominated by B, (c) misspecification, which a weighting would
  expose. Overlap looks good, so extrapolation is a small concern.
- Options: unweighted fit with per-bidder terms / weighting the displayed rows to the
  candidate mix (inverse displayed rate) as a sensitivity / shrinkage of per-bidder terms;
  in production: a small exploration share of random display. Measure error on all candidates
  (losers included) against the formula prob, which the clicks can't do.
- Decision: (user, 2026-12-24, session 5) unweighted fit on displayed ads with per-bidder terms; reweighting as a check; error on losers measured against prob; exploration named as the production remedy. Result (N04 §3.1.5): reweighting changes little (B 0.848 → 0.851, f2 4.51 → 4.92) and makes the error vs prob slightly worse (0.009 → 0.011): no sign of misspecification.

### R19 — 3.2.2 expected revenue under our own model may be optimistic
- Status: decided
- Raised: 2026-12-24, session 5 (Part 3 kickoff; nothing computed)
- Where: Part 3.2.2
- Observation (background reasoning): expected revenue = Σ second-highest bid × p̂. Ranking by
  p̂ favours ads whose p̂ is overestimated (winner's / optimizer's curse), so the revenue
  computed with our own p̂ can sit above the revenue the same allocation would earn.
- Options: report it with this caveat; check it against the formula prob on test (÷10, valid if
  R6 holds) and against realized revenue where our winner equals the historically displayed ad.
- Result 2026-12-24 (N04 §3.2.3): no optimism. Valued with the formula prob (÷10), our auctions
  earn 316.7 vs our self-valuation 301.5 (−4.8 %); over 1,000 bootstrap refits the
  self-valuation is on average −3.0 % below, above it in only 37 % of refits. Cause: systematic
  under-prediction at the low, sparse end of feature_2 where the test sits (p̂ − formula ≈
  −0.013 in every bin; 52 % of test rows below the train 5th percentile). Our winner equals the
  historical one in 99/100 auctions, so the curse has little room.
- Decision (user, 2026-12-24): report as is (no optimism; under-prediction at low feature_2 explained in N04 §3.2.1, §3.2.3).

### R20 — Model selection: criteria, and a rule revised after a first run
- Status: decided
- Raised: 2026-12-24, session 5 (N04 §3.1.2–3.1.3)
- Where: Part 3.1
- Observation: first run: random-CV log-loss on the displayed ads can't separate M2 (f1 + f2,
  no bidder), M3 (bidder + f2) and M4 (bidder + f1 + f2). The pre-stated "simplest within one
  SE" rule picked M2, which is far off on losing ads (MAE 0.049 vs prob, 192 changed winners).
- Decision so far (user, 2026-12-24): selection uses click data only. Rule: (1) within one SE
  of the best log-loss, (2) calibrated per advertiser (|z| < 2), (3) simplest. Criterion (2) was
  added after the first run; stated openly in N04. The prob comparison on all candidates is
  reported afterwards as verification, not used for the choice. Models added: M6 (per-bidder
  slopes shrunk by L2, λ by nested inner CV) and a GBM benchmark. Metrics added: NE and AUC
  (reported only). "MAE displayed" now uses out-of-fold predictions.
- Result (N04): (2) removes M2 only just (z C = −2.01); chosen **M3**. M6 λ = 3, better than M5
  (MAE lost 0.011 vs 0.017) but not better than M3 (0.007). GBM worst of the feature models
  (log-loss 0.647, MAE 0.034, 99 changed winners). Verification agrees with M3.
- For the user to judge: M2's exclusion rests on a borderline z. The supporting arguments are
  structural (M1 ≫ M0) and, here only, the prob check.
- Update 2026-12-24 (after R21 a, b): with folds stratified by bidder × click and a tuned GBM,
  M3 has the best random-CV log-loss (0.640); M2 still fails (2) (z C = −2.01); M5, M6 and GBM
  now inside the one-SE band. Verification: M3 MAE lost 0.007, 27 changed winners; M6 (λ = 0.3)
  0.008 / 26; GBM (depth 1) 0.029 / 53.
- Decision (user, 2026-12-24): M3 accepted, with the borderline z and the rule revision stated.

### R21 — Part 3.1 methodological gaps that could be tightened
- Status: decided
- Raised: 2026-12-24, session 5 (user questions on tuning, imbalance, use of prob)
- Where: Part 3.1; N04 §3.1.1–3.1.2
- Observation: (a) the GBM benchmark has fixed hyperparameters (depth 2, learning rate 0.05,
  min leaf 40); only the number of trees adapts via early stopping. (b) CV folds are stratified
  by click only, not by bidder × click, so A/C counts vary a little across folds. (c) In the 620
  no-click train auctions the displayed ad is inferred as the top bid × prob; consistent with
  all 380 clicks but not directly verifiable.
- Why it matters: (a) a critic may say the flexible benchmark wasn't given a fair chance; it is
  0.009 above the floor vs 0.004 for the logistic models, so tuning is unlikely to change the
  conclusion. (b) minor. (c) the training rows rest on this inference; stated as an assumption.
- Options: (a) small nested grid for the GBM; (b) stratify by bidder × click; (c) state only.
- Decision (user, 2026-12-24): (a) GBM tuned by nested inner 3-fold CV (depth, learning rate,
  leaf size); (b) folds stratified by bidder × click (outer and inner); (c) stated as an
  assumption. Done in N04; M3 still chosen (R20).

### R22 — Role of the test set in "error in production"
- Status: decided
- Raised: 2026-12-24, session 5 (user question after Part 3.2)
- Where: Part 3.1 (production error), Part 3.2; N04 §3.1.6, §3.2
- Observation: the test set is required for 3.2 (application). As an *evaluation* set it is weak:
  100 auctions / 28 clicks; it precedes train in time; night hours only, at the sparse low end
  of feature_2 (52 % of rows below the train 5th percentile); scoring it needs the ÷10 rescale
  and the formula to reconstruct the displayed ad. It did reveal a systematic p̂ bias of ≈ −0.013
  at low feature_2 that CV inside the train hours cannot show.
- Options: (1) temporal holdout inside train (select + fit on the first ≈ 80 % of the day, score
  the last ≈ 20 % once) as the headline production error; CV + bootstrap supporting; test
  reframed as required application + out-of-period stress test. (2) forward-chaining CV.
  (3) keep, reword only. Also: in production, refit on train + test before deploying.
- Recommendation: (1).
- Decision (user, 2026-12-24): (1).
- Result 2026-12-24 (N04 §3.1.6): past 02:10–19:37 (800 ads), future 19:38–23:59 (200 ads, 53
  clicks). The future reaches below the past feature_2 range (64 of 200 ads below 2.059). On the
  past alone the slope is not identified (2.36, CI −0.86–5.58) and the pipeline picks **M1**
  (bidder only). In the future M1 over-predicts clicks by 56 % (excess log-loss 0.058); feature_2
  models by ≈ 30 % (excess 0.015–0.019); prob stays within noise. So the holdout measures the
  "outside the training range" regime; CV measures "inside". The notebook now frames the
  production error as these two regimes.
- For the user to judge: (a) is the two-regime framing right, or should the holdout stay the
  single headline? (b) GBM is the best model on this holdout (log-loss 0.549, Σ p̂ / clicks 1.04)
  although weakest in CV; not explained, not acted on (53 clicks, one split).
- Decision (user, 2026-12-24): include all insights, two-regime framing; GBM oddity noted, not
  investigated. Added nested random CV (whole pipeline in each outer fold) as the
  "inside the range" counterpart (N04 §3.1.6a): excess 0.004 vs 0.058 (temporal).

### R23 — The selection rule is unstable: on 80 % subsets it picks M2, not M3
- Status: decided
- Raised: 2026-12-24, session 5 (N04 §3.1.6a, nested random CV)
- Where: Part 3.1; selection rule of §3.1.2
- Observation: in all 5 outer folds (800 rows each) the rule picks M2 (f1 + f2, no bidder): with
  fewer rows the per-advertiser calibration check (|z| < 2) has less power and M2's C miss stays
  under 2. Pooled nested predictions: C over-predicted 46.1 vs 35 clicks (z = −2.01). On the full
  1,000 rows M2 fails at z = −2.01 and M3 is chosen. On the temporal past the rule picks M1.
- Why it matters: the final choice (M3) depends on a borderline threshold; an interviewer can
  show the procedure flips. M3 is backed by the verification vs prob (M2 192 changed winners vs
  27) and by structure, but not reliably by the rule.
- Options:
  (a) keep M3, report the instability openly (current text);
  (b) make advertiser terms a design requirement (an auction model that ranks advertisers needs
      an advertiser-level term; standard practice: advertiser/campaign IDs are always features),
      i.e. candidates M1, M3–M6 + GBM; re-run nested CV to show the choice is then stable;
  (c) replace the |z| < 2 calibration check by a different criterion (e.g. a per-advertiser
      log-loss comparison).
- Recommendation: (b) with the instability reported, as it is a domain reason, not a threshold;
  then rerun the nested CV to confirm stability. Said openly as a change after seeing the result.
- Decision: (user, 2026-12-24, session 5) (a): keep M3 and report the instability openly (text in N04 §3.1.6a).

### R24 — How the choice of M3 is told: the comparison with `prob` did influence it
- Status: decided
- Raised: 2026-12-24, session 6 (planning the submission notebook)
- Where: Part 3.1; N04 §3.1.2–3.1.3; R20, R23
- Observation: N04 §3.1.3 says the check against `prob` on all candidates was "not used for the
  choice". But per R20, the first rule picked M2, the same first run showed M2 far off `prob` on
  the losing ads (MAE 0.049, 192 changed winners), and only then was the calibration criterion
  added, which removes M2 at z = −2.01. So `prob` influenced the choice, at least indirectly.
- Why it matters: "selected on clicks only" is hard to defend in the interview, more so because
  the rule picks M2 in all 5 nested folds (R23).
- Options: (a) keep the three-step rule and its disclosure; (b) say it directly: clicks alone
  can't separate M2 and M3; M3 is chosen because the auction compares advertisers, so it needs an
  advertiser term, and the comparison with `prob` on the losing ads supports this.
- Recommendation: (b). The model stays M3; only the explanation changes.
- Decision: (user, 2026-12-24, session 6) (b), by accepting the proposed outline; used in
  `submission/ad_auctions.py` §3.1.

### R25 — Submission 3.1: why time and feature_1 are left out
- Status: decided
- Raised: 2026-12-26, session 7 (user feedback on the draft)
- Where: `submission/ad_auctions.py` §3.1 (ad-hoc check on train, to be reproduced in the notebook)
- Observation: the draft excludes time because of the test hours, which ties 3.1 to the test set,
  and it doesn't show bidder + feature_1 + feature_2, which has the nominally best CV log-loss
  (0.6394 vs 0.6396 for the chosen model; difference 0.0001, se 0.0014).
  - Time: useful without feature_2 (LR p = 4e-5), nothing on top of it (p = 0.76). The reverse also
    holds (feature_2 on top of time: p = 0.98), so clicks can't say which is the real driver;
    feature_2 is 98 % a quadratic curve of time.
  - feature_1: strong without the bidder (p = 3e-8), nothing significant on top of it (p = 0.17).
- Options: (a) keep bidder + feature_2 and show these candidates and tests; (b) switch to
  bidder + feature_1 + feature_2; (c) add time.
- Recommendation: (a).
- Decision: (user, 2026-12-26, session 7) (a). The candidates and tests are now in
  `submission/ad_auctions.py` §3.1, which no longer refers to the test set.
