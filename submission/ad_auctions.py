# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Ad auctions: hiring assignment, Machine Learning Researcher for Advertising Systems
#
# Tomáš Novotný
#
# ## Summary
#
# | Task | Answer |
# |---|---|
# | 1.1 Win shares (by bid) | C 38.0 %, A 35.8 %, B 26.2 % |
# | 1.2 Price in each auction | the second-highest bid: median 13, mean 16.2; full list in `part1_prices.csv` |
# | 1.3 Total revenue | 16,165; a minimum price would add less than 1 % |
# | 1.4 Distribution of prices | log-normal (median 13.0, σ = 0.73), plus 4.2 % zeros from auctions with one bidder |
# | 1.5 Willingness to pay | per click: C highest (not significantly above A), B lowest |
# | 1.6 Price over time | no trend, no daily pattern, no dependence on earlier prices |
# | 2.1 Factors | feature_1: ad quality, specific to the advertiser. feature_2: context of the page view during the day, such as traffic |
# | 2.3 Win shares (by online bid) | B 70.3 %, A 15.5 %, C 14.2 %; caused by the higher click probability of B's ads |
# | 2.4 Price per click | median 9.63 in auctions with at least two bidders |
# | 2.5 Total revenue | 4,548 from the observed clicks (4,643 expected) |
# | 3.1 Click model | logistic regression on bidder and feature_2; cross-validated log-loss 0.640, where the best achievable is about 0.638 |
# | 3.2.1 Test predictions | mean click probability A 0.152, B 0.294, C 0.143; all in `part3_test_predictions.csv` |
# | 3.2.2 Expected revenue, test auctions | 301.5, with a 95 % range of about 140–460 |
#
# **What I found most interesting**
#
# 1. **Average bids mislead about willingness to pay.** B looks second on average, but only because
#    it skips cheap auctions. Within the same auction B bids the least per click. Per *impression*
#    the order reverses and B values the slot most (1.5).
# 2. **`prob` follows an exact formula**, which can be recovered from the data. It shows that
#    feature_1 decides who wins and feature_2 only how likely a click is (2.1).
# 3. **Ranking by online bid costs some revenue and brings many clicks**: 4.9 % less expected
#    revenue than ranking by bid, for 27 % more expected clicks (2.5).
# 4. **A losing ad's `click = 0` is not an observation of a visitor.** The model is therefore
#    trained only on ads that were displayed (3.1).
# 5. **The test features are on a 10× larger scale than the training ones.** Used as they are, they
#    give a click probability of 1 for every ad (3.2.1).
#
# ## Assumptions
#
# The assignment leaves a few cases open. These are my choices:
#
# | Situation | Choice | Why |
# |---|---|---|
# | Missing bid | the bidder did not take part | bids match the rows of the features file exactly |
# | Tie for the highest bid (108 of 1,000 auctions) | each of the k tied bidders gets 1/k of the win | equals the expected share under a random draw; the price is the same whoever wins |
# | Only one bidder (42 auctions) | price 0 | the rules define no other price; the effect of a minimum price is studied in 1.3 and 2.5 |
# | "First" and "second" in Part 2 | order by online bid | only then is the price never above the winner's own bid |
# | Revenue in 2.5 | price × observed click | the clicks are known; the expected revenue serves as a check |
# | Test features | divided by 10 | evidence in 3.2.1 |

# %% [markdown]
# ## Setup
#
# The four CSV files are expected next to this notebook (or in `data/raw/`).

# %%
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from IPython.display import display
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests

pd.set_option("display.precision", 3, "display.max_colwidth", None)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
SEED = 0  # for all random samples shown in the tables
BIDDERS = ["A", "B", "C"]
COLORS = {"A": "#257de0", "B": "#e0711f", "C": "#2a9d55"}
WIN = [f"win_{b}" for b in BIDDERS]

DATA = next(
    p
    for p in map(Path, [".", "data", "data/raw", "../data/raw"])
    if (p / "bids_train.csv").exists()
)


def load(split):
    """Return the bids (one row per auction) and the features joined with the bids (one row per ad)."""
    bids = pd.read_csv(DATA / f"bids_{split}.csv", parse_dates=["time"]).set_index("auction_id")
    features = pd.read_csv(DATA / f"features_{split}.csv", parse_dates=["time"])
    long = bids[BIDDERS].stack().dropna().rename("bid").rename_axis(["auction_id", "bidder_id"])
    ads = features.merge(long.reset_index(), on=["auction_id", "bidder_id"], validate="1:1")
    assert len(ads) == len(features) == len(long)  # every bid has its features and vice versa
    assert bids.index.is_unique and (long > 0).all() and ads["click"].isin([0, 1]).all()
    ads["click"] = ads["click"].astype(int)
    return bids, ads.sort_values(["auction_id", "bidder_id"]).reset_index(drop=True)


bids, ads = load("train")
bids_test, ads_test = load("test")

# %% [markdown]
# # Data
#
# There are two pairs of files. The *bids* files have one row per auction, the *features* files one
# row per bid. The training files cover 1,000 auctions and the test files 100, all from one day.
# The test auctions come first, before the training ones.

# %%
display(
    pd.DataFrame(
        {
            name: {
                "auctions": len(b),
                "bids": len(a),
                "from": b["time"].min().strftime("%H:%M"),
                "to": b["time"].max().strftime("%H:%M"),
                **{f"missing bids of {k}": b[k].isna().sum() for k in BIDDERS},
                **{
                    f"auctions with {n} bidder(s)": (b[BIDDERS].count(axis=1) == n).sum()
                    for n in (1, 2, 3)
                },
                "clicks": a["click"].sum(),
                "most clicks in one auction": a.groupby("auction_id")["click"].sum().max(),
            }
            for name, b, a in [("train", bids, ads), ("test", bids_test, ads_test)]
        }
    )
)
gaps = pd.concat([bids_test, bids])["time"].sort_values().diff().dt.total_seconds()
print(f"seconds between consecutive auctions: {gaps.min():.0f} to {gaps.max():.0f}")
print("random rows of the joined training data:")
display(ads.sample(5, random_state=SEED).sort_index())
print("bids:")
display(ads.groupby("bidder_id")["bid"].describe().round(1))
print("features:")
display(
    pd.concat({"train": ads, "test": ads_test}, names=["file"])
    .groupby("file", sort=False)[["feature_1", "feature_2"]]
    .agg(["mean", "min", "max"])
    .round(2)
)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
edges = np.unique(np.geomspace(1, 130, 16).round()) - 0.5  # bids are whole numbers
for b in BIDDERS:
    ax[0].hist(bids[b].dropna(), bins=edges, histtype="step", lw=2, color=COLORS[b], label=b)
ax[0].set(
    xscale="log", xlabel="bid (log scale)", ylabel="number of bids", title="Bids of each bidder"
)
ax[0].legend(title="bidder", frameon=False)
ax[1].scatter(bids["A"], bids["C"], s=8, alpha=0.5, color="0.4")
ax[1].set(
    xscale="log",
    yscale="log",
    xlabel="bid of A",
    ylabel="bid of C",
    title="Bids of A and C in the same auction",
)
plt.tight_layout()
plt.show()
print("rank correlation of bids in the same auction:")
display(bids[BIDDERS].corr(method="spearman").round(2))

# %% [markdown]
# What matters for the rest of the notebook:
#
# - **Not everyone bids every time.** 42 training auctions have a single bidder, so there is no
#   second price (see 1.3).
# - **The three bidders have very similar bid distributions**, right-skewed and close to
#   symmetric on a log scale.
# - **Bids in the same auction are strongly correlated.** Some slots are simply worth more to
#   everyone, so bidders should be compared within the same auction (see 1.5).
# - **There is at most one click per auction**, because only the winner is displayed.
# - **The test features are about ten times larger than the training ones** (see 3.2.1).
#
# # Part 1: auctions
#
# Parts 1 and 2 use the same mechanism: rank by a score, and the winner pays just enough to match the
# runner-up. In Part 1 the score is the bid; in Part 2 it is bid × click probability. One function
# therefore covers both, and Part 1 is the special case where every probability is 1.


# %%
def run_auctions(bids, probs=None, reserve=0.0):
    """Second-price auctions; one row per auction, one column per bidder, NaN = not taking part.

    Ads are ranked by score = bid × prob (prob = 1 if not given). The winner pays
    second score / own prob. A single bidder pays 0 unless there is a reserve (a minimum score).
    k bidders tied at the top each get a 1/k share of the win.
    """
    b = bids[BIDDERS].to_numpy(float)
    p = np.ones_like(b) if probs is None else probs[BIDDERS].to_numpy(float)
    assert (np.isnan(p) <= np.isnan(b)).all()  # every bid needs a probability
    score = np.where(np.isnan(b), -np.inf, b * p)
    ranked = np.sort(score, axis=1)[:, ::-1]
    top, second = ranked[:, 0], np.where(np.isfinite(ranked[:, 1]), ranked[:, 1], 0.0)

    sold = top >= reserve
    at_top = (score == top[:, None]) & sold[:, None]
    n_tied = at_top.sum(axis=1)
    share = at_top / np.maximum(n_tied, 1)[:, None]
    to_beat = np.where(sold, np.maximum(second, reserve), 0.0)  # in units of the score
    price = (share * to_beat[:, None] / np.nan_to_num(p, nan=1.0)).sum(axis=1)

    out = pd.DataFrame(share, index=bids.index, columns=WIN)
    out["price"] = price
    out["winner_bid"] = (share * np.nan_to_num(b)).sum(axis=1)
    out["winner_prob"] = (share * np.nan_to_num(p)).sum(axis=1)
    out["expected_revenue"] = to_beat  # price × winner's prob
    out["n_bidders"] = (~np.isnan(b)).sum(axis=1)
    out["n_tied"] = n_tied
    assert (out["price"] <= out["winner_bid"] + 1e-9).all()  # nobody pays more than they bid
    return out


# Checks against examples worked out by hand
example = pd.DataFrame([[10, 7, 3], [8, 8, 5], [np.nan, 6, np.nan]], columns=BIDDERS)
r = run_auctions(example)
assert r["price"].tolist() == [7, 8, 0]  # regular, tie, single bidder
assert r[WIN].to_numpy().tolist() == [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0]]
# Scores 10 × 0.1 = 1 and 7 × 0.5 = 3.5 and 3 × 0.5 = 1.5: B wins and pays 1.5 / 0.5 = 3
r = run_auctions(example.iloc[[0]], pd.DataFrame([[0.1, 0.5, 0.5]], columns=BIDDERS))
assert r["win_B"].item() == 1 and np.isclose(r["price"].item(), 3)


def wide(ads, column):
    """One row per ad -> one row per auction, one column per bidder."""
    return ads.pivot(index="auction_id", columns="bidder_id", values=column)[BIDDERS]


def sample_auctions(case, n=1):
    """Pick n random auctions of every case; `case` is a Series of labels indexed by auction."""
    return case.groupby(case).sample(n, random_state=SEED).sort_values().index


# %% [markdown]
# ## 1.1 Win percentages
#
# **C wins 38.0 % of all auctions, A 35.8 % and B 26.2 %.**
#
# In 108 auctions two or three bidders share the highest bid, and the assignment does not say who
# wins then. I **split the win equally**: each of the k tied bidders gets 1/k. This is what each of
# them would get on average if the winner were drawn at random. To confirm it, I also draw the
# winners at random 1,000 times. The table includes the common shortcut `idxmax`, which always
# picks the first column.

# %%
part1 = run_auctions(bids)
rng = np.random.default_rng(SEED)
at_top = part1[WIN].to_numpy() > 0
draws = []
for _ in range(1000):
    drawn = np.where(at_top, rng.random(at_top.shape), -1).argmax(axis=1)  # one of the tied bidders
    draws.append(np.bincount(drawn, minlength=3) / len(part1))
draws = 100 * np.array(draws)
naive = bids[BIDDERS].idxmax(axis=1).value_counts(normalize=True)[BIDDERS]
display(
    pd.DataFrame(
        {
            "equal split, win %": 100 * part1[WIN].mean().to_numpy(),
            "random draws, mean win %": draws.mean(axis=0),
            "random draws, sd": draws.std(axis=0),
            "idxmax, win % (biased)": 100 * naive.to_numpy(),
            "auctions entered": bids[BIDDERS].notna().sum().to_numpy(),
        },
        index=BIDDERS,
    ).round(2)
)
print(f"ties at the top: {(part1.n_tied > 1).sum()}")
print(
    f"random draws in which C wins more often than A: {(draws[:, 2] > draws[:, 0]).sum()} of 1,000"
)

# %% [markdown]
# The random draws agree with the equal split, and C stays ahead of A in nearly all of them.
# `idxmax` would give every tie to the first column and wrongly put A first. B's low share is
# partly due to taking part less often.
#
# ## 1.2 Price in each auction
#
# **The price is the second-highest bid: median 13, mean 16.2, range 0–103.** All 1,000 prices are
# saved to `part1_prices.csv`. The table shows two random auctions of every case that can occur:
#
# - with a **tie at the top**, the second-highest bid equals the highest, so the winner pays its own
#   bid, whoever that is;
# - with a **single bidder** there is no second bid and the price is 0 (discussed in 1.3).

# %%
prices = bids.join(part1[["price", "n_bidders", "n_tied"]])
prices.to_csv("part1_prices.csv")
case = (
    prices["n_bidders"].astype(str)
    + " bidders, "
    + prices["n_tied"].map(
        {1: "one highest bid", 2: "two tied at the top", 3: "three tied at the top"}
    )
)
case = case.where(prices["n_bidders"] > 1, "1 bidder").rename("case")
display(case.value_counts().sort_index().to_frame("auctions"))
display(prices.assign(case=case).loc[sample_auctions(case, 2), ["case", *BIDDERS, "price"]])
display(prices["price"].describe().to_frame().T)

# %% [markdown]
# ## 1.3 Total revenue
#
# **The total revenue is 16,165**, in the units of the bids.
#
# ### Auctions with a single bidder
#
# In 42 auctions only one bidder took part. The rule "pay the second-highest bid" then gives no
# price. I use **0**, because the assignment mentions no minimum price, and inventing one would
# change the results.
#
# A real seller would hardly give the slot away. The usual remedy is a **minimum (reserve) price
# r**: bids below r are rejected, and the winner pays the second bid or r, whichever is higher. A
# higher r earns more from single bidders, but leaves some slots unsold. Which r is best for the
# seller? I compute the revenue for every r. Because the best r on the same data looks better than
# it really is, I also choose r on four fifths of the auctions and measure the gain on the rest
# (5-fold cross-validation, repeated 20 times).


# %%
def reserve_study(reserves, revenue):
    """`revenue`: one row per reserve (the first is 0), one column per auction."""
    total = pd.Series(revenue.sum(axis=1), reserves)
    gains = []
    for rep in range(20):
        gain = 0
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(revenue.T):
            best = revenue[:, tr].sum(axis=1).argmax()
            gain += (revenue[best, te] - revenue[0, te]).sum()
        gains.append(gain / total.iloc[0])
    print(
        f"best reserve {total.idxmax()}: revenue {total.max():,.0f} ({total.max() / total.iloc[0] - 1:+.2%})"
    )
    print(f"gain on auctions not used to choose it: {np.mean(gains):+.2%}")
    return total


print(f"total revenue: {part1.price.sum():,.0f}")
reserves = np.arange(0, 41)  # bids are whole numbers
revenue_r = np.array([run_auctions(bids, reserve=r)["price"] for r in reserves])
by_reserve = reserve_study(reserves, revenue_r)
single = (part1["n_bidders"] == 1).to_numpy()
gain = revenue_r - revenue_r[0]
best = by_reserve.idxmax()
print(
    f"at r = {best}: single bidders {gain[best, single].sum():+.0f}, other auctions {gain[best, ~single].sum():+.0f}"
)
print(
    f"smallest r with less revenue than no reserve: {by_reserve.index[by_reserve < by_reserve[0]][0]}"
)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(reserves, gain.sum(axis=1), color="0.2", lw=2, label="all auctions")
ax.plot(reserves, gain[:, single].sum(axis=1), color="#257de0", label="single bidder")
ax.plot(reserves, gain[:, ~single].sum(axis=1), color="#e0711f", label="two or three bidders")
ax.axhline(0, color="0.6", lw=1, ls="--")
ax.set(
    xlim=(0, 20),
    ylim=(-2500, 500),
    xlabel="minimum price r (bid units)",
    ylabel="change in revenue (bid units)",
    title="Effect of a minimum price on revenue",
    xticks=range(0, 21, 2),
)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# **A minimum price would add less than 1 %.** The best value is r = 4, with 0.96 % more revenue.
# The gain is the same on auctions not used to choose r, because every split chooses the same
# value. All of it comes from single bidders. In the other auctions, competition already sets the
# price, and a higher r mostly leaves slots unsold. From r = 7 the seller would lose money.
#
# The study assumes that bidders would not change their bids and that an unsold slot is worth
# nothing. If the seller can fill it with another ad, a higher r pays off.
#
# The total of 16,165 follows the rules of Part 1, where every winner pays. Under the rules of
# Part 2 the winner pays only for a click, and the income is much lower (see 2.5).
#
# ## 1.4 Distribution of prices
#
# **Prices are approximately log-normal** with median 13.0 and σ = 0.73, plus a 4.2 % probability
# of a zero price when there is only one bidder.
#
# - **Which data.** The task asks about prices from the seller's view, so I use the prices paid,
#   not all bids. The zeros come from the rule for single bidders and I treat them separately. This
#   leaves 958 prices.
# - **Candidates.** The histogram is right-skewed and prices are positive, so I try four common
#   distributions with this shape.
# - **Fitting: maximum likelihood (MLE).** It chooses the parameters under which the observed
#   prices are most probable. It works the same way for all four candidates, and AIC needs it.
# - **Comparison: AIC.** It rewards a good fit and penalises extra parameters. Only differences
#   between models matter, so the table shows the distance from the best one, which is 0 for the
#   best model by definition.
# - **Test: chi-square goodness of fit.** AIC only says which candidate is best, not whether it is
#   good. The test asks whether the observed counts of prices differ from those the distribution
#   predicts. I do not use the usual Kolmogorov–Smirnov test, because it assumes continuous data
#   without repeated values, and prices are whole numbers. A *small* p-value rejects the distribution.

# %%
positive = part1.loc[part1.price > 0, "price"].to_numpy()
candidates = {
    "log-normal": stats.lognorm,
    "gamma": stats.gamma,
    "Weibull": stats.weibull_min,
    "exponential": stats.expon,
}
fitted = {name: dist(*dist.fit(positive, floc=0)) for name, dist in candidates.items()}

# Bins of whole-number prices with at least 20 observations each; the last one is open-ended
starts, count = [int(positive.min())], 0
for value, n in zip(*np.unique(positive, return_counts=True)):
    count += n
    if count >= 20:
        starts.append(int(value) + 1)
        count = 0
if count < 20:
    starts.pop()
observed = np.histogram(positive, bins=[*starts, np.inf])[0]

rows = []
for name, dist in fitted.items():
    k = 1 if name == "exponential" else 2  # number of fitted parameters
    cdf = np.append(dist.cdf(np.array(starts) - 0.5), 1.0)  # price 7 covers 6.5 to 7.5
    expected = np.diff(cdf) / np.diff(cdf).sum() * len(positive)
    chi2 = ((observed - expected) ** 2 / expected).sum()
    aic = 2 * k - 2 * dist.logpdf(positive).sum()
    rows.append([name, aic, chi2, stats.chi2.sf(chi2, len(observed) - 1 - k)])
fit_table = pd.DataFrame(rows, columns=["distribution", "AIC", "chi-square", "chi-square p-value"])
fit_table["AIC, distance from the best"] = fit_table["AIC"] - fit_table["AIC"].min()
display(fit_table.set_index("distribution").round(3))
sigma, _, median = fitted["log-normal"].args
print(
    f"log-normal: sigma {sigma:.3f}, median {median:.2f}; zero prices {(part1.price == 0).mean():.1%}"
)


def aic(dist, x, k):
    return 2 * k - 2 * dist.logpdf(x, *dist.fit(x, floc=0)).sum()


bids_aic = pd.Series(
    {n: aic(d, ads["bid"], 1 if n == "exponential" else 2) for n, d in candidates.items()}
)
print("the same distance for all bids:", (bids_aic - bids_aic.min()).round().to_dict())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(positive, bins=np.arange(0.5, 104.5, 2), density=True, color="0.8", label="observed")
x = np.linspace(0.5, 80, 400)
for (name, dist), color in zip(fitted.items(), ["#257de0", "#f47230", "#00b894", "#f2a600"]):
    ax[0].plot(x, dist.pdf(x), color=color, label=name)
ax[0].set(xlim=(0, 80), xlabel="price (bid units)", ylabel="density", title="Prices and fits")
ax[0].legend(frameon=False)
q = (np.arange(len(positive)) + 0.5) / len(positive)
ax[1].plot(fitted["log-normal"].ppf(q), np.sort(positive), "o", ms=3, color="#257de0")
ax[1].plot([0, 110], [0, 110], "--", lw=1, color="0.5")
ax[1].set(
    xlabel="log-normal quantile (bid units)",
    ylabel="observed quantile (bid units)",
    title="Observed vs log-normal prices (Q–Q plot)",
)
plt.tight_layout()
plt.show()

# %% [markdown]
# The log-normal is clearly the best by AIC and the only candidate the test does not reject. The
# right figure compares observed prices with those expected from the log-normal: points on the line
# mean agreement. Only the few largest prices are lower than expected. It is a good description, not
# an exact law, since a price is the second-highest of two or three correlated bids.
#
# ## 1.5 Willingness to pay
#
# **C has the highest willingness to pay per click and B the lowest.** C's lead over A is not
# statistically significant.
#
# **What I measure.** In a second-price auction the best strategy is to bid what the slot is really
# worth to you, so the *bid* shows the willingness to pay. The price paid does not, because it is
# set by the competitors.
#
# **How I compare.** Average bids are misleading, because B tends to skip cheap auctions. I compare
# bidders **within the same auction**, using a linear regression of log(bid) with one term for each
# auction (how valuable the slot is) and one for each bidder. The bidder terms then say by how many
# percent one bidder bids more than another for the same slot.
#
# **Two units.** Part 2 explains that advertisers pay only when their ad is clicked, so a bid is the
# willingness to pay *per click*. What the display itself is worth to them is
# bid × click probability, the willingness to pay *per impression*. I report both.
#
# **Tests.** All are Wald tests on the regression, with standard errors clustered by auction because
# bids in one auction are not independent.
# 1. *Do the three bidders differ at all?* One joint test of all three.
# 2. *Which ones differ?* The joint test cannot say who is highest or lowest, so I then compare
#    pairs. The regression still uses all auctions with two or three bidders at once. I adjust
#    the p-values for making three comparisons (Holm's method).

# %%
several = ads[ads.groupby("auction_id")["bid"].transform("size") >= 2].copy()
several["log_bid"] = np.log(several["bid"])
several["log_value"] = np.log(several["bid"] * several["prob"])

tables = []
for label, y in [("per click (bid)", "log_bid"), ("per impression (bid × prob)", "log_value")]:
    fit = smf.ols(f"{y} ~ C(bidder_id) + C(auction_id)", several).fit(
        cov_type="cluster", cov_kwds={"groups": several["auction_id"].to_numpy()}
    )
    b, c = "C(bidder_id)[T.B]", "C(bidder_id)[T.C]"  # differences from A
    joint = fit.wald_test(f"{b} = 0, {c} = 0", scalar=True)
    print(f"{label}: joint test of all three bidders, p = {joint.pvalue:.1g}")
    rows = []
    for pair, contrast in [("B vs A", b), ("C vs A", c), ("C vs B", f"{c} - {b}")]:
        test = fit.t_test(f"{contrast} = 0")
        effect = 100 * np.expm1([np.squeeze(test.effect), *test.conf_int()[0]])
        rows.append([label, pair, *effect, float(np.squeeze(test.pvalue))])
    table = pd.DataFrame(
        rows, columns=["willingness to pay", "pair", "difference %", "CI low", "CI high", "p"]
    )
    table["p-value (Holm)"] = multipletests(table.pop("p"), method="holm")[1]
    tables.append(table)
display(pd.concat(tables).set_index(["willingness to pay", "pair"]).round(3))

without_b = bids["B"].isna()
others = bids[["A", "C"]].mean(axis=1)
print("plain average bid:", bids[BIDDERS].mean().round(2).to_dict())
print(
    f"median bid of A and C: {others[without_b].median()} when B is absent, "
    f"{others[~without_b].median()} when B takes part"
)

# %% [markdown]
# - **Per click:** in the same auction B bids about 5 % less than A, and C about 8 % more than B.
#   The plain averages put B second only because B's bids come from more expensive auctions.
# - **Per impression, the order reverses:** B's value is about 61 % above A's, while A and C cannot
#   be told apart. B offers less for a click, but its ads are clicked much more often, so the slot
#   is worth most to B.
#
# The values in the table are bids, so the ranking per click is my answer. For the seller, the
# ranking per impression matters more, as Part 2 shows. Both assume that bidders bid their true
# value. Limited budgets could make them bid less.
#
# ## 1.6 Price over time
#
# **The price shows no trend, no daily pattern and no dependence on earlier prices.**
#
# Single prices vary a lot, so I add a moving median and the middle half of prices in a one-hour
# window. A median is not pulled up by the few very high prices. The right figure is a standard
# time-series tool, the autocorrelation function: how strongly a price is related to the price one,
# two, … auctions earlier. The auctions are evenly spaced, so this is straightforward to use.
#
# **Tests.** I choose rank-based tests where possible, because prices are skewed.
# - *Is there a trend?* Spearman rank correlation of price and time.
# - *Does the price differ between hours?* Kruskal–Wallis test, which compares many groups without
#   assuming normal data.
# - *Does the price depend on previous prices?* Ljung–Box test, which checks many autocorrelations
#   at once. I use 10 auctions back and 46, about one hour.

# %%
series = part1["price"].set_axis(bids["time"]).sort_index()
rolling = series.rolling("60min", center=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), width_ratios=[2, 1])
ax[0].scatter(series.index, series, s=7, color="0.7", label="one auction")
ax[0].fill_between(
    series.index,
    rolling.quantile(0.25),
    rolling.quantile(0.75),
    color="#257de0",
    alpha=0.2,
    lw=0,
    label="middle 50 %, 1-hour window",
)
ax[0].plot(series.index, rolling.median(), color="#257de0", lw=2, label="median, 1-hour window")
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax[0].set(
    xlabel="time on 2022-01-01",
    ylabel="price (bid units)",
    title="Price paid in each auction",
    ylim=(-3, 122),
)
ax[0].legend(frameon=False, ncol=3, fontsize=9)
plot_acf(
    series, lags=46, zero=False, ax=ax[1], color="#257de0", vlines_kwargs={"colors": "#257de0"}
)
ax[1].set(
    xlabel="number of auctions back",
    ylabel="autocorrelation",
    ylim=(-0.2, 0.2),
    title="Autocorrelation (band: 95 % range if independent)",
)
plt.tight_layout()
plt.show()

trend = stats.spearmanr(np.arange(len(series)), series)
hours = stats.kruskal(*[g for _, g in series.groupby(series.index.hour)])
box = acorr_ljungbox(series, lags=[10, 46])["lb_pvalue"]
display(
    pd.DataFrame(
        {
            "test": [
                "Spearman correlation",
                "Kruskal–Wallis",
                "Ljung–Box, 10 back",
                "Ljung–Box, 46 back",
            ],
            "question": [
                "trend",
                "difference between hours",
                "dependence on past prices",
                "dependence on past prices",
            ],
            "p-value": [trend.pvalue, hours.pvalue, *box],
        }
    )
    .set_index("test")
    .round(2)
)
print(f"rank correlation with time: {trend.statistic:.3f}")

# %% [markdown]
# None of the tests finds a pattern. In the autocorrelation figure, one or two of the 46 values can
# be expected outside the band by chance. So there is nothing for a forecasting model such as ARIMA to
# use. This does not prove independence, but it supports treating the prices as draws from one
# distribution in 1.4. The data cover a single day, so weekly or seasonal patterns cannot be
# assessed.
#
# # Part 2: online auctions
#
# ## 2.1 What do factors 1 and 2 capture?
#
# **feature_1 behaves like the quality of the ad, with an effect specific to the advertiser.
# feature_2 behaves like the context of the page view, which changes during the day, such as traffic
# or user activity.**
#
# ### Where the factors vary


# %%
def variance_explained(y, groups):
    return 1 - ((y - y.groupby(groups).transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum()


display(
    pd.DataFrame(
        {
            f: {
                "variance explained by auction": variance_explained(ads[f], ads["auction_id"]),
                "variance explained by bidder": variance_explained(ads[f], ads["bidder_id"]),
                "rank correlation with bid": stats.spearmanr(ads[f], ads["bid"]).statistic,
            }
            for f in ["feature_1", "feature_2"]
        }
    ).T.round(3)
)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for b in BIDDERS:
    s = ads["bidder_id"] == b
    ax[0].scatter(
        ads.loc[s, "feature_1"], ads.loc[s, "prob"], s=5, alpha=0.5, color=COLORS[b], label=b
    )
ax[0].set(xlabel="feature_1", ylabel="prob", title="feature_1: a separate cluster per advertiser")
ax[0].legend(title="bidder", frameon=False, markerscale=2)
by_auction = ads.groupby("auction_id").first()
ax[1].scatter(by_auction["time"], by_auction["feature_2"], s=5, color="0.4")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax[1].set(
    xlabel="time on 2022-01-01", ylabel="feature_2", title="feature_2: a smooth curve over the day"
)
plt.tight_layout()
plt.show()

# %% [markdown]
# feature_1 belongs to the advertiser's ad. feature_2 is the same for all ads in an auction and
# follows the time of day.
#
# ### How the factors make up `prob`
#
# `prob` lies between 0 and 1, and click models are typically logistic regressions. In such a model
# the log-odds, log(prob / (1 − prob)), are a sum of simple terms. I therefore fit linear
# regressions to the log-odds and add terms until nothing is left to explain.

# %%
ads["log_odds"] = logit(ads["prob"])
steps = {
    "both features": "log_odds ~ feature_1 + feature_2",
    "+ a level for each bidder": "log_odds ~ feature_1 + feature_2 + C(bidder_id)",
    "+ a feature_1 slope for each bidder": "log_odds ~ C(bidder_id) + C(bidder_id):feature_1 + feature_2 - 1",
}
rows = {}
for name, spec in steps.items():
    fit = smf.ols(spec, ads).fit()
    rows[name] = {
        "R²": f"{fit.rsquared:.4f}",
        "largest error in log-odds": f"{fit.resid.abs().max():.1e}",
    }
display(pd.DataFrame(rows).T)
print("coefficients of the last model:")
print(fit.params.round(6).to_string())

# %% [markdown]
# The last model has no error left beyond computer rounding, and its coefficients are round
# numbers. So this is the formula behind `prob` (σ is the logistic function, which turns log-odds
# back into a probability):
#
# $$\text{prob} = \sigma(-10 + 4\cdot\text{feature\_2} + w\cdot\text{feature\_1}),\qquad
# w_A = 0.2,\; w_B = 0.5,\; w_C = 0.1$$
#
# ### What each factor does in the auction
#
# I switch off one factor at a time by replacing its term with the average, and run the auctions
# again by online bid. I also check both factors against the real clicks of the displayed ads,
# using a logistic regression.

# %%
W = {"A": 0.2, "B": 0.5, "C": 0.1}


def formula(ads):
    return expit(-10 + 4 * ads["feature_2"] + ads["bidder_id"].map(W) * ads["feature_1"])


def different_winners(x, y):
    """Number of auctions with a different winner; ties count as fractions."""
    return len(x) - (x[WIN].to_numpy() * y.loc[x.index, WIN].to_numpy()).sum()


assert np.allclose(formula(ads), ads["prob"], atol=1e-12)

bids_wide = wide(ads, "bid")
online = run_auctions(bids_wide, wide(ads, "prob"))
assert (online["n_tied"] == 1).all()

term1 = ads["bidder_id"].map(W) * ads["feature_1"]
term2 = 4 * ads["feature_2"]
switched_off = {
    "nothing (actual auctions)": ads["prob"],
    "feature_1": expit(-10 + term2 + term1.mean()),
    "feature_2": expit(-10 + term2.mean() + term1),
}
rows = {}
for name, p in switched_off.items():
    alt = run_auctions(bids_wide, wide(ads.assign(p=p), "p"))
    rows[name] = {
        "auctions with a different winner": different_winners(alt, online),
        **{f"win % {b}": 100 * alt[f"win_{b}"].mean() for b in BIDDERS},
    }
display(pd.DataFrame(rows).T.rename_axis("switched off").round(1))
term1_level = term1.groupby(ads["bidder_id"]).transform("mean")
alt = run_auctions(bids_wide, wide(ads.assign(p=expit(-10 + term2 + term1_level)), "p"))
print(
    f"only the variation of feature_1 within each advertiser switched off: "
    f"{different_winners(alt, online):.0f} different winners"
)

winner = online[WIN].idxmax(axis=1).str[-1]
ads["displayed"] = ads["bidder_id"] == ads["auction_id"].map(winner)
shown = ads[ads["displayed"]].sort_values("auction_id").reset_index(drop=True)
assert shown["click"].sum() == ads["click"].sum() == 380  # every click is on the online winner
clicks_fit = smf.logit("click ~ C(bidder_id) + feature_1 + feature_2", shown).fit(disp=0)
print("real clicks, logistic regression:")
for f in ["feature_1", "feature_2"]:
    low, high = clicks_fit.conf_int().loc[f]
    print(f"  {f} coefficient {clicks_fit.params[f]:.1f} (95 % CI {low:.1f} to {high:.1f})")

# %% [markdown]
# | | feature_1 | feature_2 |
# |---|---|---|
# | varies with | the advertiser (94 % of its variance) | the auction (100 %), following a daily curve |
# | effect on `prob` | weight differs by advertiser, by far the largest for B | the same for everyone |
# | role in the auction | decides who wins | sets how likely a click is, rarely who wins |
# | confirmed by real clicks | cannot be separated from the bidder | yes |
#
# - **feature_1:** without it, all ads in an auction have the same click probability, so the ranking
#   is that of Part 1. What matters is almost only the difference *between* advertisers. Its
#   variation *within* one advertiser changes the winner in just 12 auctions. It cannot be compared
#   directly between advertisers: C has higher values than A but a lower weight, and ends up with a
#   slightly lower click probability.
# - **feature_2:** it could describe traffic on the seller's website or the activity of its users.
#   The data cannot confirm this. In particular, auctions arrive at the same pace all day, so
#   feature_2 is not the number of auctions.
#
# These are interpretations of the data, not documented meanings. The exact, round formula
# also suggests that the data are simulated.
#
# ## 2.2 Online bids and 2.3 winners
#
# **By online bid, B wins 70.3 % of the auctions, A 15.5 % and C 14.2 %.** B gains 44 percentage
# points compared with Part 1. The first table shows one random auction of each case.

# %%
ads["online_bid"] = ads["bid"] * ads["prob"]
kept = (part1.loc[online.index, WIN].to_numpy() * online[WIN].to_numpy()).sum(axis=1)
case = pd.Series(
    np.select(
        [online["n_bidders"] == 1, kept == 1, kept == 0],
        ["single bidder", "same winner as in Part 1", "different winner"],
        "tie in Part 1, decided by prob",
    ),
    online.index,
    name="case",
)
sample = ads[ads["auction_id"].isin(sample_auctions(case))]
display(
    sample.assign(case=sample["auction_id"].map(case), winner=sample["displayed"]).set_index(
        ["case", "auction_id", "bidder_id"]
    )[["bid", "prob", "online_bid", "winner", "click"]]
)
comparison = pd.DataFrame(
    {
        "Part 1: by bid, %": 100 * part1[WIN].mean().to_numpy(),
        "Part 2: by online bid, %": 100 * online[WIN].mean().to_numpy(),
        "mean bid": ads.groupby("bidder_id")["bid"].mean(),
        "mean prob": ads.groupby("bidder_id")["prob"].mean(),
        "mean online bid": ads.groupby("bidder_id")["online_bid"].mean(),
    }
)
comparison.insert(2, "change, p.p.", comparison.iloc[:, 1] - comparison.iloc[:, 0])
display(comparison.round(2))
print(
    f"auctions that change winner (ties counted as fractions): {different_winners(online, part1):.0f}"
)

# %% [markdown]
# **The cause is the click probability of B's ads.** The three offer similar amounts for a click, but
# B's ads are about 1.7× as likely to be clicked. This comes from the feature_1 term, as 2.1 shows.
#
# All 380 clicks belong to the winner by online bid, so this is how the ads were really allocated.
# The Part 1 ranking is hypothetical.
#
# ## 2.4 Price per click
#
# **In auctions with at least two bidders the median price per click is 9.63, on average 69 % of
# the winner's bid.** The rule gives
#
# $$\text{price per click} = \frac{\text{p.p. of the second}}{\text{p.p. of the first}}\times
# \text{bid of the second} = \frac{\text{online bid of the second}}{\text{p.p. of the first}}$$
#
# This is the lowest bid with which the winner would still have won. A better ad therefore pays less
# per click against the same competitor. A single bidder has no second, so its price is 0 as in
# Part 1. The table shows two random auctions of each case.

# %%
online["click"] = ads.groupby("auction_id")["click"].sum()
online["winner"] = winner
ranked = ads.sort_values("online_bid", ascending=False)
place = ranked.groupby("auction_id").cumcount()
columns = {"bidder_id": "bidder", "bid": "bid", "prob": "p.p.", "online_bid": "online bid"}
first, second = (
    ranked[place == k].set_index("auction_id")[list(columns)].rename(columns=columns)
    for k in (0, 1)
)
detail = pd.concat({"first": first, "second": second}, axis=1).sort_index()
rule = detail["second", "p.p."] / detail["first", "p.p."] * detail["second", "bid"]
assert np.allclose(rule.fillna(0), online["price"])  # the rule as written agrees with the function
detail["result", "price per click"] = online["price"]
detail["result", "click"] = online["click"]
detail["result", "paid"] = online["price"] * online["click"]
case = pd.Series(
    np.where(online["n_bidders"] == 1, "single bidder, ", "two or three bidders, "), online.index
)
case = case + np.where(online["click"] == 1, "clicked", "not clicked")
sample = detail.loc[sample_auctions(case, 2)]
display(sample.set_index(case[sample.index].rename("case"), append=True).swaplevel().round(3))

multi = online["n_bidders"] >= 2
print(
    f"median {online.loc[multi, 'price'].median():.2f}, mean {online.loc[multi, 'price'].mean():.2f}, "
    f"price / bid {(online.price / online.winner_bid)[multi].mean():.0%}"
)

# %% [markdown]
# ## 2.5 Total revenue
#
# **The total revenue is 4,548**, the sum of prices in auctions where the winner was clicked.
#
# I also compute the **expected revenue**: price × click probability of the winner (`prob`), summed
# over all auctions. It is the average revenue if the same auctions were repeated many times with
# new visitors. I use it for two things:
#
# 1. **A check of the total.** If `prob` is right, the actual and the expected revenue should
#    differ only by chance.
# 2. **What if the ads were ranked by bid alone, still paying per click?** In 453 auctions a
#    different ad would be displayed. Nobody saw that ad there, so we cannot know whether it would
#    have been clicked. Its `prob` is the best available replacement. I compare both rankings by
#    expected revenue, so that they are measured in the same way.

# %%
realized = (online["price"] * online["click"]).sum()
expected = online["expected_revenue"].sum()
sd = np.sqrt((online.price**2 * online.winner_prob * (1 - online.winner_prob)).sum())
print(f"actual revenue {realized:,.2f}, expected {expected:,.2f}")
print(f"difference {realized - expected:+.0f}; standard deviation due to random clicks {sd:.0f}")

# Ranking by bid as in Part 1; the winner pays the second bid if clicked
prob_wide = wide(ads, "prob").loc[part1.index]
bid_rank_prob = (part1[WIN].to_numpy() * prob_wide.fillna(0).to_numpy()).sum(axis=1)
rankings = pd.DataFrame(
    {
        "expected revenue": [(part1["price"] * bid_rank_prob).sum(), expected],
        "expected clicks": [bid_rank_prob.sum(), online["winner_prob"].sum()],
    },
    index=["ranking by bid", "ranking by online bid"],
)
rankings.loc["difference, %"] = 100 * (rankings.iloc[1] / rankings.iloc[0] - 1)
display(rankings.round(1))

print("minimum online bid:")
reserves = np.round(np.arange(0, 8.01, 0.1), 1)
revenue_r = [run_auctions(bids_wide, wide(ads, "prob"), r)["expected_revenue"] for r in reserves]
by_reserve = reserve_study(reserves, np.array(revenue_r))

# %% [markdown]
# - **Check:** the actual revenue is well within the range of chance, so `prob` agrees with the clicks.
# - **Not comparable with Part 1:** 16,165 assumed that every winner pays, while here only the 380
#   clicked ones do.
# - **Trade-off:** ranking by online bid brings 4.9 % less expected revenue but 27 % more expected
#   clicks than ranking by bid. It gives up some immediate revenue for ads people actually click.
#   This result is only as good as `prob` is for ads that were not displayed, which the
#   clicks cannot verify.
# - **Minimum price:** with payment per click, the minimum applies to the online bid. The
#   conclusion is the same as in 1.3: the best value adds less than 1 %.
#
# Both comparisons assume that advertisers would not change their bids.
#
# # Part 3: model
#
# ## 3.1 Click model
#
# **My model is a logistic regression on the bidder and feature_2, trained on displayed ads.**
#
# ### What to train on
#
# A losing ad was never shown, so its `click = 0` says nothing about visitors. The auction needs
# P(click | displayed). Training on all rows would instead estimate the probability of winning
# *and* being clicked, which is far too low for A and C, as the table shows. This leaves 1,000 ads
# with 380 clicks.

# %%
display(
    ads.groupby("bidder_id")
    .agg(
        rows=("click", "size"),
        displayed=("displayed", "sum"),
        clicks=("click", "sum"),
        click_rate_all_rows=("click", "mean"),
        mean_prob=("prob", "mean"),
    )
    .assign(click_rate_displayed=shown.groupby("bidder_id")["click"].mean())
    .round(3)
)

# %% [markdown]
# The displayed ads are not a random sample, because they won using `prob`. But who won depended only
# on the bid, the bidder and the two features. A model using these features is therefore not
# biased by it, provided its form is right. The practical problem is precision: A and C have
# fewer than 40 clicks each.
#
# ### Which inputs are useful?
#
# The candidates are the **bidder**, **feature_1**, **feature_2** and the **time** of day. I do not
# use the *bid*, because an advertiser could then raise its predicted click probability just by
# bidding more, nor `prob`, because the task is to build my own model.
#
# **Test.** For each input I ask whether adding it improves a logistic regression more than chance
# would. The likelihood-ratio test is the standard choice for comparing a model with a
# larger version of itself. Time enters as a curve (hour and hour squared), since feature_2 also
# rises and falls once a day.

# %%
for df in (ads, ads_test, shown):
    df["hour"] = (df["time"] - df["time"].dt.normalize()).dt.total_seconds() / 3600
TIME = "hour + I(hour**2)"


def logistic_fit(spec, df):
    return smf.glm(f"click ~ {spec}", df, family=sm.families.Binomial()).fit()


questions = [
    ("feature_1", "feature_2", "feature_2 + feature_1"),
    ("feature_1", "bidder_id + feature_2", "bidder_id + feature_2 + feature_1"),
    ("bidder", "feature_2", "feature_2 + bidder_id"),
    ("bidder", "feature_1 + feature_2", "feature_1 + feature_2 + bidder_id"),
    ("feature_2", "bidder_id", "bidder_id + feature_2"),
    ("feature_2", f"bidder_id + {TIME}", f"bidder_id + {TIME} + feature_2"),
    ("time", "bidder_id", f"bidder_id + {TIME}"),
    ("time", "bidder_id + feature_2", f"bidder_id + feature_2 + {TIME}"),
]
rows = []
for added, small, large in questions:
    m0, m1 = logistic_fit(small, shown), logistic_fit(large, shown)
    p = stats.chi2.sf(2 * (m1.llf - m0.llf), m1.df_model - m0.df_model)
    rows.append([added, small.replace(TIME, "time").replace("bidder_id", "bidder"), f"{p:.2g}"])
display(
    pd.DataFrame(rows, columns=["added input", "to a model with", "p-value"]).set_index(
        "added input"
    )
)
curve = smf.ols(f"feature_2 ~ {TIME}", ads.drop_duplicates("auction_id")).fit()
print(f"share of the variance of feature_2 explained by time: {curve.rsquared:.1%}")

# %% [markdown]
# - **feature_1 is useful, but mainly because it identifies the advertiser.** It clearly helps when
#   the bidder is not in the model. Once the bidder is known, it adds nothing significant. This
#   agrees with 2.1: 94 % of its variance is the difference between advertisers.
# - **feature_2 and time carry the same information.** Either one clearly helps, and neither adds
#   anything to the other, because feature_2 is almost exactly a smooth curve of time. Clicks alone
#   cannot say which is the real cause. I prefer feature_2: it needs one parameter instead of two,
#   and it describes the situation directly, so it can still work on a day with a different pattern.
#
# ### Choosing the model
#
# I compare models from the simplest to the more complex: a constant (no inputs), single inputs,
# their combinations, the form of the formula from 2.1 with a feature_1 slope for each bidder, and
# boosted trees, which could find patterns that a logistic regression cannot.
#
# **Measure.** The price is calculated from the predicted probability, so a prediction that is 20 %
# too high changes the price even when the ads are ranked correctly. I therefore use **log-loss**,
# which rewards accurate probabilities. AUC only measures the ranking and is shown for information.
#
# **Method.** 5-fold cross-validation, repeated 5 times: the model is always scored on ads it has not
# seen. The last two columns compare the models with `prob` on the *losing* ads, which have no
# click labels.

# %%
CHOSEN = "bidder + feature_2"
SPECS = {
    "constant": "1",
    "feature_1": "feature_1",
    "bidder": "bidder_id",
    "feature_2": "feature_2",
    "feature_1 + feature_2": "feature_1 + feature_2",
    "bidder + feature_2": "bidder_id + feature_2",
    "bidder + time": f"bidder_id + {TIME}",
    "bidder + feature_2 + time": f"bidder_id + feature_2 + {TIME}",
    "bidder + feature_1 + feature_2": "bidder_id + feature_1 + feature_2",
    "bidder × feature_1 + feature_2": "bidder_id * feature_1 + feature_2",
}


def strata(df):
    return df["bidder_id"] + df["click"].astype(str)


def logistic(spec):
    return lambda df: logistic_fit(spec, df).predict


def boosted_trees(df):
    def x(d):
        return np.column_stack(
            [d["feature_1"], d["feature_2"], d["bidder_id"].map({"A": 0, "B": 1, "C": 2})]
        )

    trees = HistGradientBoostingClassifier(
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=20,
        categorical_features=[2],
        random_state=0,
    )
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(df, strata(df)))
    grid = {"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1]}
    search = GridSearchCV(trees, grid, scoring="neg_log_loss", cv=folds).fit(x(df), df["click"])
    return lambda new: search.predict_proba(x(new))[:, 1]


MODELS = {name: logistic(spec) for name, spec in SPECS.items()} | {"boosted trees": boosted_trees}


def log_loss_rows(y, p):
    return -np.where(y == 1, np.log(p), np.log(1 - p))


# Folds keep each bidder's share of clicks
N_REPEATS = 5
y = shown["click"].to_numpy()
cv = {name: np.zeros((N_REPEATS, len(shown))) for name in MODELS}
for rep in range(N_REPEATS):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(shown, strata(shown)):
        for name, fit in MODELS.items():
            cv[name][rep, te] = fit(shown.iloc[tr])(shown.iloc[te])

loss = {name: log_loss_rows(y, p).mean(axis=0) for name, p in cv.items()}
reference_loss = log_loss_rows(y, shown["prob"].to_numpy())
lost = ads[~ads["displayed"]]
rows = {}
for name, fit in MODELS.items():
    predict = fit(shown)
    diff = loss[name] - loss[CHOSEN]
    alt = run_auctions(bids_wide, wide(ads.assign(p=np.asarray(predict(ads))), "p"))
    rows[name] = {
        "log-loss": loss[name].mean(),
        "difference from chosen": diff.mean(),
        "standard error": diff.std(ddof=1) / np.sqrt(len(y)),
        "AUC": np.mean([roc_auc_score(y, p) for p in cv[name]]),
        "mean error vs prob, losing ads": np.abs(np.asarray(predict(lost)) - lost["prob"]).mean(),
        "auctions with a different winner": different_winners(alt, online),
    }
rows["prob (reference)"] = {
    "log-loss": reference_loss.mean(),
    "difference from chosen": (reference_loss - loss[CHOSEN]).mean(),
    "standard error": (reference_loss - loss[CHOSEN]).std(ddof=1) / np.sqrt(len(y)),
    "AUC": roc_auc_score(y, shown["prob"]),
}
table = pd.DataFrame(rows).T
digits = [4, 4, 4, 3, 3, 0]
display(
    pd.DataFrame(
        {
            c: [f"{v:.{d}f}" if pd.notna(v) else "–" for v in table[c]]
            for c, d in zip(table, digits)
        },
        index=table.index,
    )
)

# %% [markdown]
# **What the clicks can tell.** Models with the advertiser (through the bidder or feature_1) *and*
# the daily context (feature_2 or time) come close to `prob`. That is about the best achievable
# log-loss, because a click is mostly chance. More complex models bring no clear improvement.
#
# **What they cannot tell.** The best few models are too close to separate. Adding feature_1 to
# my model gives a marginally lower log-loss, but the difference is a fraction of its standard error.
# The same is true of feature_1 + feature_2, without the bidder. My first rule, "the simplest model
# within one standard error of the best", in fact picked that one. The comparison with `prob` on
# the losing ads then showed the problem: it would change the winner in 191 of 1,000 auctions,
# against 29 for the chosen model. It takes C's higher feature_1 for better quality, although C's ads
# are not clicked more often.
#
# **My choice is bidder + feature_2.** An auction compares advertisers, so the model needs a
# reliable level for each of them. Adding feature_1 makes the predictions for losing ads worse, not
# better. The same holds for the form of the formula: with fewer than 40 clicks each for A and C,
# their feature_1 slopes cannot be estimated well. With more data I would expect feature_1 to
# become useful.
#
# In a real system there would be no `prob` to compare with. One would show a small random share of
# ads to get labels for ads that normally lose.
#
# ### The chosen model

# %%
model = logistic_fit(SPECS[CHOSEN], shown)
display(
    pd.concat([model.params, model.conf_int(), model.pvalues], axis=1)
    .set_axis(["coefficient", "CI low", "CI high", "p-value (Wald)"], axis=1)
    .round(3)
)
ads["prediction"] = model.predict(ads)
p_cv = cv[CHOSEN].mean(axis=0)
groups = pd.DataFrame({"p": p_cv, "click": y}).groupby(pd.qcut(p_cv, 10, labels=False))
predicted, rate, size = groups["p"].mean(), groups["click"].mean(), groups.size()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([0.1, 0.6], [0.1, 0.6], "--", lw=1, color="0.5", label="prediction = reality")
ax[0].errorbar(
    predicted,
    predicted,
    yerr=1.96 * np.sqrt(predicted * (1 - predicted) / size),
    fmt="none",
    color="0.7",
    capsize=3,
    label="95 % range of chance",
)
ax[0].plot(predicted, rate, "o", color="#257de0", label="100 ads with similar predictions")
ax[0].set(
    xlabel="average predicted click probability",
    ylabel="share of ads actually clicked",
    title="Predictions vs real clicks (displayed ads)",
    ylim=(0.05, 0.7),
)
ax[0].legend(frameon=False, loc="upper left")
ax[1].plot([0.1, 0.6], [0.1, 0.6], "--", lw=1, color="0.5")
for b in BIDDERS:
    s = ads["bidder_id"] == b
    ax[1].scatter(
        ads.loc[s, "prob"], ads.loc[s, "prediction"], s=6, alpha=0.5, color=COLORS[b], label=b
    )
ax[1].set(
    xlabel="prob (reference)",
    ylabel="prediction of my model",
    title="Predictions vs prob (all ads, including losing)",
)
ax[1].legend(title="bidder", frameon=False, markerscale=2)
plt.tight_layout()
plt.show()
outside = np.abs(rate - predicted) > 1.96 * np.sqrt(predicted * (1 - predicted) / size)
print(f"groups outside the range of chance: {outside.sum()} of 10")

# %% [markdown]
# **The model.** The probability of a click grows with feature_2, and in the same context an ad of B
# has about 2.3 times the odds of an ad of A. C does not differ from A.
#
# **Left figure: are the probabilities right?** A single prediction cannot be checked, because an ad
# is either clicked or not. A group can. I sort the displayed ads by their predicted probability
# (from cross-validation) and split them into ten groups of 100. If the average prediction in a
# group is 30 %, about 30 of its 100 ads should be clicked, and the point lies on the dashed line.
# The grey bars show how far a point can move by chance even if the model is right. One of the
# ten points lies just outside its bar, which is not unusual, and the points show no systematic
# deviation from the line.
#
# **Right figure:** each point is one ad. My predictions stay close to `prob` even for the losing ads,
# on which the model was not trained.
#
# ### What error can be expected in production?
#
# The answer depends on whether production will look like the training data, so I split the question:
#
# | | Question | Method |
# |---|---|---|
# | **A** | What error do I expect if production resembles the training data? | cross-validation |
# | **B** | What can happen if it does not? | train on the first part of the day, predict the evening |
# | **C** | How uncertain is a single predicted probability? | bootstrap |
#
# **A is my main answer.** Cross-validation is the right estimate when the training data are chosen
# well, so that they represent the traffic the model will meet.
#
# #### A. Production resembles the training data

# %%
se = loss[CHOSEN].std(ddof=1) / np.sqrt(len(y))
print(f"log-loss {loss[CHOSEN].mean():.3f} (standard error {se:.3f})")
print(f"  for comparison: constant {loss['constant'].mean():.3f}, prob {reference_loss.mean():.3f}")
print(f"predicted / observed clicks: {p_cv.sum() / y.sum():.2f}")
print(
    f"mean difference between prediction and prob, all ads: {(ads.prediction - ads.prob).abs().mean():.3f}"
)

# %% [markdown]
# **I expect a log-loss of about 0.64.** Nearly all of it is the randomness of clicks, which no model
# can remove: the reference `prob` reaches 0.638. In terms of probabilities, my predictions
# differ from `prob` by about 0.01 on average.
#
# #### B. Production differs from the training data
#
# To imitate this, I train on the first 80 % of the displayed ads and predict the last 20 %, the
# evening, when feature_2 falls to values the model has rarely or never seen.

# %%
past, evening = shown.iloc[:800], shown.iloc[800:]
y_evening = evening["click"].to_numpy()
evening_predictions = {name: np.asarray(fit(past)(evening)) for name, fit in MODELS.items()}
evening_predictions["prob (reference)"] = evening["prob"].to_numpy()
print(
    f"training until {past.time.max():%H:%M}; evening: {len(evening)} ads, {y_evening.sum()} clicks"
)
print(
    f"evening ads with feature_2 lower than any in training: {(evening.feature_2 < past.feature_2.min()).sum()}"
)
display(
    pd.DataFrame(
        {
            name: {
                "log-loss": log_loss_rows(y_evening, p).mean(),
                "predicted / observed clicks": p.sum() / y_evening.sum(),
            }
            for name, p in evening_predictions.items()
        }
    ).T.round(3)
)
past_model = logistic_fit(SPECS[CHOSEN], past)
low, high = past_model.conf_int().loc["feature_2"]
print(
    f"feature_2 coefficient without the evening: {past_model.params['feature_2']:.2f} "
    f"(95 % CI {low:.2f} to {high:.2f})"
)

# %% [markdown]
# **The model then predicts about 30 % too many clicks.** Part of this is chance, as even `prob` is
# 11 % too high on these 53 clicks. The result shows the size of the risk, not a precise figure.
#
# - **Time is worse than feature_2 here.** The models with time predict about 70 % too many clicks,
#   because the daily curve has to be extended into hours it was not fitted on.
# - **Boosted trees did best in this one evening.** They were not better in A, and with 53 clicks I
#   do not take this as a reason to change the model, but I would watch it on more data.
# - **The test is slightly optimistic**, because I chose the inputs using the whole day. Without the
#   evening, the effect of feature_2 is not even statistically significant.
#
# #### C. Uncertainty of a single prediction
#
# The model would be a little different if other visitors had come. The bootstrap imitates this:
#
# 1. draw 1,000 ads at random from the 1,000 displayed ads, *with replacement*, so some ads repeat
#    and others are missing;
# 2. fit the model on this sample and predict the click probability of every ad;
# 3. repeat 1,000 times. The standard deviation of the 1,000 predictions for an ad is its
#    uncertainty.
#
# I keep the 1,000 fitted models and use them again for the expected revenue in 3.2.2.


# %%
def design(df):
    b = df["bidder_id"]
    return np.column_stack([np.ones(len(df)), b == "B", b == "C", df["feature_2"]]).astype(float)


rng = np.random.default_rng(1)
X = design(shown)
boot_coef, distinct = [], []
for _ in range(1000):
    i = rng.integers(0, len(X), len(X))
    distinct.append(len(np.unique(i)))
    boot_coef.append(sm.GLM(y[i], X[i], family=sm.families.Binomial()).fit().params)
boot_coef = np.array(boot_coef)
print(f"different ads in one sample: {np.mean(distinct):.0f} on average")
spread = pd.Series(expit(boot_coef @ design(ads).T).std(axis=0)).groupby(ads["bidder_id"]).median()
display(
    pd.DataFrame(
        {
            "median prediction": ads.groupby("bidder_id")["prediction"].median(),
            "typical standard deviation": spread,
        }
    ).round(3)
)

# %% [markdown]
# **A single prediction is uncertain by roughly ±0.02 for B and ±0.04 for A and C** (one standard
# deviation). A and C are less certain because they have fewer clicks.
#
# **In production** I would therefore train on several full days, so that the training data cover all
# conditions, retrain regularly, and monitor the predicted against the observed clicks by advertiser
# and hour. New advertisers would need a fallback, for example the average advertiser.
#
# ## 3.2 Test auctions
#
# ### 3.2.1 Predicted click probabilities
#
# **Scale of the features.** The average values of both features are about ten times larger in the
# test file than in the training file.

# %%
print("mean values of the features:")
display(
    pd.concat(
        {
            "train": ads.groupby("bidder_id")[["feature_1", "feature_2"]].mean(),
            "test": ads_test.groupby("bidder_id")[["feature_1", "feature_2"]].mean(),
        },
        axis=1,
    ).round(2)
)
bids_test_wide = wide(ads_test, "bid")
scaled = ads_test.assign(feature_1=ads_test["feature_1"] / 10, feature_2=ads_test["feature_2"] / 10)
for label, df in [("as given", ads_test), ("divided by 10", scaled)]:
    p = formula(df)
    result = run_auctions(bids_test_wide, wide(df.assign(p=p), "p"))
    share = result[WIN].set_axis(BIDDERS, axis=1).stack()
    on_top = df.set_index(["auction_id", "bidder_id"]).index.map(share) > 0
    print(
        f"{label:14s} smallest prob {p.min():.3f}, largest {p.max():.3f}; "
        f"clicks on the winning ad: {df.loc[on_top, 'click'].sum()} of {df['click'].sum()}"
    )

# %% [markdown]
# **I divide the test features by 10.** The ratio is about ten for every bidder and both features,
# which looks like a change of units. There is also a stronger check. Only a displayed ad can be
# clicked, so clicks must fall on the auction winners. If I compute the winners with the
# formula from 2.1, this holds for all 28 clicks after dividing, but only for 13 of them on the
# original scale. The check assumes that the same formula produced the test data.
#
# The test file does contain the `click` column. I use it only for this check and for a comparison
# in 3.2.2, not for training or choosing the model. In practice I would first ask the data owner
# about the scale.
#
# **Predictions.** `prob` is missing in the test file, but the formula from 2.1 can compute it. This
# lets me compare my predictions with what the other model would have said.

# %%
scaled["prediction"] = model.predict(scaled)
scaled["prob_formula"] = formula(scaled)
scaled[["auction_id", "bidder_id", "prediction"]].to_csv("part3_test_predictions.csv", index=False)
n_bidders = scaled.groupby("auction_id").size()
case = n_bidders.map({1: "1 bidder", 2: "2 bidders", 3: "3 bidders"})
sample = scaled[scaled["auction_id"].isin(sample_auctions(case))]
print("random test auctions, one for each number of bidders:")
display(
    sample.set_index(["auction_id", "bidder_id"])[
        ["bid", "feature_1", "feature_2", "prediction", "prob_formula"]
    ].round(3)
)
error = scaled["prediction"] - scaled["prob_formula"]
summary = scaled.groupby("bidder_id")["prediction"].agg(["size", "mean", "min", "max"])
summary["mean of formula"] = scaled.groupby("bidder_id")["prob_formula"].mean()
display(summary.round(3))
print(
    f"prediction vs formula: correlation {np.corrcoef(scaled.prediction, scaled.prob_formula)[0, 1]:.3f}, "
    f"mean absolute error {error.abs().mean():.3f}, mean error {error.mean():+.3f}"
)
similar = shown[shown["feature_2"] <= scaled["feature_2"].max()]
print(
    f"displayed training ads with feature_2 as low as in the test: {len(similar)} of {len(shown)}, "
    f"from hours {sorted(similar.time.dt.hour.unique().tolist())}"
)

fig, ax = plt.subplots(figsize=(5, 4))
for b in BIDDERS:
    s = scaled["bidder_id"] == b
    ax.scatter(
        scaled.loc[s, "prob_formula"],
        scaled.loc[s, "prediction"],
        s=10,
        alpha=0.6,
        color=COLORS[b],
        label=b,
    )
ax.plot([0.1, 0.37], [0.1, 0.37], "--", lw=1, color="0.5")
ax.set(xlabel="prob from the formula", ylabel="prediction of my model", title="Test ads")
ax.legend(title="bidder", frameon=False, markerscale=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# My predictions order the ads almost exactly as the formula does, but are slightly too low, by about
# 0.013. The reason is the time of the test auctions, 00:00–02:09. There are no training data
# from these hours, and feature_2 is low. Training ads with similarly low values come only from the
# early morning and late evening, 130 of the 1,000. A small error in the estimated effect of
# feature_2 then shows most.
#
# ### 3.2.2 Expected total revenue
#
# **The expected total revenue from the 100 test auctions is 301.5**, in bid units.
#
# The auctions run by the rules of Part 2, with my predictions in place of `prob`. The expected
# revenue of one auction is price × predicted click probability of the winner. Two things make the
# result uncertain: clicks are random, and the model is only estimated. For the second, I
# repeat the calculation with the 1,000 bootstrap models from 3.1.

# %%
result = run_auctions(bids_test_wide, wide(scaled, "prediction"))
revenue = result["expected_revenue"].sum()
click_sd = np.sqrt((result.price**2 * result.winner_prob * (1 - result.winner_prob)).sum())
boot_revenue = [
    run_auctions(bids_test_wide, wide(scaled.assign(p=p), "p"))["expected_revenue"].sum()
    for p in expit(boot_coef @ design(scaled).T)
]
model_sd = np.std(boot_revenue)
total_sd = np.hypot(click_sd, model_sd)
print(
    f"expected revenue {revenue:.1f}; expected clicks {result.winner_prob.sum():.1f}; "
    f"auctions with a single bidder (price 0): {(result.n_bidders == 1).sum()}"
)
print(
    f"standard deviation: random clicks {click_sd:.1f}, model {model_sd:.1f}, together {total_sd:.1f}"
)
print(f"approximate 95 % range {revenue - 1.96 * total_sd:.0f} to {revenue + 1.96 * total_sd:.0f}")

# Comparison with the formula and with the clicks in the test file
formula_wide = wide(scaled, "prob_formula")
reference = run_auctions(bids_test_wide, formula_wide)
own_by_formula = (
    result["price"] * (result[WIN].to_numpy() * formula_wide.fillna(0).to_numpy()).sum(axis=1)
).sum()
test_clicks = scaled.groupby("auction_id")["click"].sum()
display(
    pd.Series(
        {
            "my auctions, my predictions (the answer)": revenue,
            "my auctions, click probability from the formula": own_by_formula,
            "auctions run with the formula, expected": reference["expected_revenue"].sum(),
            "auctions run with the formula, from the clicks in the test file": (
                reference["price"] * test_clicks
            ).sum(),
        },
        name="revenue",
    )
    .to_frame()
    .round(1)
)
print(
    f"same winner with my model and the formula: {100 - different_winners(result, reference):.0f} of 100"
)

# %% [markdown]
# With only about 26 expected clicks, the actual revenue could reasonably be anywhere between about
# 140 and 460. The randomness of clicks contributes somewhat more to this range than the uncertainty
# of the model.
#
# The estimate is probably slightly low, because the predictions are. The comparisons with the
# formula and with the observed clicks give 317–327, well within the range.
#
# # Limitations and next steps
#
# - **Little data from one day.** Nothing can be said about weekly patterns or seasonality, and the
#   conclusions about A and C rest on fewer than 40 clicks each.
# - **Probably simulated data.** The exact formula and evenly spaced auctions point to it. It
#   allowed checks that real data would not, such as the error on ads that were never displayed.
# - **Fixed bids.** Comparisons of auction rules assume advertisers would not react. In reality
#   they would, so I would confirm such a change with an A/B test.
#
# With real traffic, my next steps would be:
# 1. show a small random share of ads, to get unbiased labels for ads that normally lose;
# 2. train on several weeks, and let advertiser effects share information so that small and new
#    advertisers get sensible predictions;
# 3. monitor the scale of the inputs and the calibration of the predictions, which would catch both
#    the tenfold change of units and the evening error.
