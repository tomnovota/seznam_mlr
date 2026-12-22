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
- Status: open
- Raised: 2026-12-22, setup session (ad-hoc pandas check, to be reproduced in a notebook)
- Where: Part 3; `bids_train.csv` vs `bids_test.csv`
- Observation: train timestamps span 2022-01-01 02:10:56 – 23:59:00; test spans
  2022-01-01 00:00:00 – 02:09:37 (auction_id 0–99 vs 100–1099).
- Why it matters: "What error can be expected in production?" Evaluation on the test set means
  predicting the *past*. A validation scheme that respects time may also be needed.
- Options: random CV only / time-based split / both, with a discussion.
- Decision:

### R2 — `features_test.csv` contains a `click` column
- Status: open
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 3.2; translator note T7
- Observation: the assignment says the test data come "without estimated click probabilities". The
  `prob` column is indeed missing, but `click` is present (265 rows, mean 0.1057, against 0.1439 in
  train).
- Why it matters: it can be used to evaluate the model and to compare expected with realized
  revenue. It must **not** be used as a feature (leakage).
- Options: ignore it / use it for evaluation only, stated explicitly.
- Decision:

### R3 — `click` depends on winning the auction
- Status: open
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 2 intro, Part 3.1
- Observation: per the text, losers always have click = 0. In train, 620 auctions have 0 clicks and
  380 have exactly 1.
- Why it matters: a model trained on all rows mixes "did it win" with "would it be clicked if
  shown". The quantity the auction needs is the click probability *given display*.
- Options: train on winners only / all rows with a win indicator / something else. Also: winners
  were chosen using `prob`, which may cause selection bias.
- Decision:

### R4 — Missing bids mean the bidder didn't take part
- Status: open
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 1
- Observation: NaN counts in train are A 88, B 161, C 110. The (auction, bidder) pairs with a bid
  match `features_train.csv` exactly (2,641 = 2,641 after the join).
- Why it matters: second price and the win share depend on this. Auctions with a single bidder
  have no second bid, so their price is undefined; a reserve price may be needed.
- Options: to be decided once the counts of single-bidder auctions and ties are computed.
- Decision:

### R5 — `feature_2` is constant within an auction
- Status: open
- Raised: 2026-12-22, setup session (ad-hoc check)
- Where: Part 2.1
- Observation: `feature_2` has a single unique value per auction_id; `feature_1` varies by bidder.
- Why it matters: it hints that feature_2 is a context or page factor and feature_1 is an
  ad-specific factor. To be investigated, not assumed.
- Decision:
