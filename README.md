# Ad auctions: a take-home assignment in machine learning for advertising

My solution to the hiring assignment for *Machine Learning Researcher for Advertising Systems* at
Seznam.cz: second-price auctions, online ad auctions ranked by bid × click probability, and a click
model. The assignment is in [docs/assignment/](docs/assignment/) (Czech original and an English
working translation).

**Where to start:** [submission/ad_auctions.py](submission/ad_auctions.py) is the source of the
submitted notebook. [submission/ad_auctions_cz.md](submission/ad_auctions_cz.md) is a Czech report
with the same results, tables and figures, without code.

## Main results

| Part | Result |
|---|---|
| 1. Second-price auctions | Win shares C 38.0 %, A 35.8 %, B 26.2 %; revenue 16,165; prices approximately log-normal |
| 2. Online auctions | Ranked by bid × click probability, B wins 70.3 %, because its ads are clicked more often; revenue 4,548 from the observed clicks |
| 3. Click model | Logistic regression on bidder and `feature_2`; cross-validated log-loss 0.640, against 0.638 for the provided `prob` |
| 3. Test auctions | Expected revenue 301.5, with a 95 % range of about 140–460 |

Findings that shaped the solution:

- `prob` follows an exact formula that can be recovered from the data, so the data are probably
  simulated.
- A losing ad was never displayed, so its `click = 0` says nothing about visitors. The model is
  trained on displayed ads only.
- The test features are on a 10× larger scale than the training ones and have to be rescaled.
- The data cover one day, and A and C have fewer than 40 clicks each. When trained on the first part of
  the day, the model predicts about 30 % too many clicks in the evening.

## Repository

| Path | Content |
|---|---|
| [submission/](submission/) | Self-contained final notebook (source) and the Czech report |
| [notebooks/](notebooks/) | Working notebooks: exploration (00, 01) and Parts 1–3 (02–04) |
| [src/seznam_mlr/](src/seznam_mlr/) | Auction mechanics, data loading and click model used by the working notebooks |
| [tests/](tests/) | Tests, including hand-computed auctions, ties and single bidders |
| [docs/worklog.md](docs/worklog.md) | What was done in each session, with results and decisions |
| [docs/review_log.md](docs/review_log.md) | Open questions, options considered and the decision on each |
| [docs/ai_usage.md](docs/ai_usage.md) | AI use by session |
| [CLAUDE.md](CLAUDE.md) | Working rules for the AI assistant |

Notebooks are stored as `.py` files (jupytext), without outputs.

## Running it

The data belong to Seznam.cz and are not included. Put the four CSV files in `data/raw/`
(see [data/README.md](data/README.md)), then:

```bash
uv sync
uv run pytest
cd submission
uv run jupytext --to ipynb --execute ad_auctions.py   # creates ad_auctions.ipynb with outputs
```

## How I worked with AI

I solved this assignment with **Claude Code** (Claude Opus 5.5, later 5.6). The AI wrote most of the
code, the tests and the first drafts of the texts, including the Czech report. I directed the work,
decided on the methods and interpretations, and reviewed the results. I kept the process in the
repository so that it can be checked.

**The rules**, written down in [CLAUDE.md](CLAUDE.md) before the analysis started:

- **Discuss first, then implement.** The AI proposes an approach with alternatives and I decide.
- **One step at a time.** The results of one step decide what comes next.
- **No number without code.** Every figure must come from code that was run.
- **Doubts are written down.** Uncertain points go to the [review log](docs/review_log.md) with
  options and a recommendation. It has 25 entries, each with a recorded decision.
- **Don't trust the assignment blindly.** Its statements are checked against the data.

**Decisions I made** from the options discussed, for example:

- splitting a tied win equally, and using price 0 with a single bidder plus a study of a minimum
  price;
- comparing willingness to pay within the same auction instead of by average bids;
- training only on displayed ads and dividing the test features by 10;
- keeping bidder + `feature_2` as the model, and stating openly that clicks alone cannot separate
  the best candidates.

**Where the AI needed correcting.** Its output was often good but not reliable without review:

- It misdescribed a check of the feature scale as being "at midnight". I caught it, and the evidence
  was then split into checks that need an assumption and checks that do not.
- An audit I asked for found wrong numbers and wording in its Part 1 texts.
- I challenged its plan for Part 3 as anchored on earlier notes. The rethink added a key criterion:
  how accurate the model is on ads that lost.
- My review of the submission draft led to a better explanation of the model choice, named
  statistical tests and samples that cover every case.

**How results were checked:** automated tests of the auction rules, a simple and a fast
implementation compared on random auctions, quoted numbers compared with executed outputs, and the
final notebook rerun in a clean folder.
