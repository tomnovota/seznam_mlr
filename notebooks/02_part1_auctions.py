# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python (seznam-mlr)
#     language: python
#     name: seznam-mlr
# ---

# %% [markdown]
# # 02 — Part 1: second-price auctions
#
# Data: `bids_train.csv` (1,000 auctions, bidders A, B, C; a missing bid = did not take part).
# Rules: the highest bid wins and pays the second-highest bid. The mechanics live in
# `seznam_mlr.auction` and are covered by `tests/test_auction.py`.
#
# Edge-case decisions (see `docs/review_log.md`):
# - **Tie at the top (R7):** each of the k tied bidders gets 1/k of the win; the price is the
#   tied bid. A seeded random tie-break is the robustness check.
# - **Single bidder (R4):** no second bid, so the price is 0 (rules as written, no reserve).
#   A reserve-price what-if (seller's view) is added to 1.3.
#
# **Reading Part 1 against the rest of the data.** Part 1 describes a stylised auction: the
# highest bid wins and the winner pays once per auction. The same 1,000 auctions appear again in
# Part 2 (`features_train.csv`), and there two things are different: the advertiser pays **only
# when its ad is clicked**, so a bid is a price **per click**; and the ad that was actually shown
# is the one with the highest **bid × click probability**. Part 1 is answered by its rules as
# stated. Where the per-click reality changes the meaning of an answer, a note says so: 1.1 (the
# winners are not the ads that were shown), 1.3 (the revenue is not the seller's real income) and
# 1.5 (willingness to pay per click vs per impression). These notes look ahead to Part 2 data
# (R11, R13, R17).

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from seznam_mlr.auction import random_tiebreak, run_auctions
from seznam_mlr.data import BIDDERS, bids_to_long, load_bids, load_features
from seznam_mlr.paths import DATA_PROCESSED

pd.set_option("display.width", 120)
pd.set_option("display.precision", 3)
BLUE = "#257de0"  # single-series colour (dataviz default palette, slot 1)

bids = load_bids("train").set_index("auction_id")
res = run_auctions(bids)
res.insert(0, "time", bids["time"])

# Sanity checks against the exploration notebook (N00 §6)
assert len(res) == 1000
assert (res["n_bidders"] == 1).sum() == 42
assert res["n_tied"].value_counts().to_dict() == {1: 892, 2: 97, 3: 11}
assert np.isclose(res[[f"win_{b}" for b in BIDDERS]].to_numpy().sum(), len(res))
res.head(3)

# %% [markdown]
# ## 1.1 Win percentages
#
# The assignment defines the win percentage as **wins / all auctions** (translator note T1).
# Under a k-way tie each tied bidder counts 1/k of a win, which equals the expected share under a
# fair random tie-break.

# %%
win_cols = [f"win_{b}" for b in BIDDERS]
wins = res[win_cols].sum().rename(lambda c: c.removeprefix("win_"))
share_main = wins / len(res)

# Robustness: one random winner per tied auction, repeated over many seeds.
N_SEEDS = 1000
sims = pd.DataFrame(
    [
        random_tiebreak(res, seed=s).value_counts(normalize=False).reindex(BIDDERS, fill_value=0)
        for s in range(N_SEEDS)
    ]
) / len(res)

# Ties each bidder is part of (how much of its share depends on the tie rule)
in_ties = (res.loc[res["n_tied"] >= 2, win_cols] > 0).sum().rename(lambda c: c.removeprefix("win_"))

table_11 = pd.DataFrame(
    {
        "wins (1/k ties)": wins,
        "win % (main)": 100 * share_main,
        f"random tie-break: mean % ({N_SEEDS} seeds)": 100 * sims.mean(),
        "random tie-break: sd (pp)": 100 * sims.std(),
        "ties involved in": in_ties,
    }
)
assert np.isclose(share_main.sum(), 1.0)
b_last = (sims["B"] < sims[["A", "C"]].min(axis=1)).all()
print(
    f"seeds where C > A: {(sims['C'] > sims['A']).sum()}, C = A: {(sims['C'] == sims['A']).sum()}, "
    f"A > C: {(sims['A'] > sims['C']).sum()}; B last in all seeds: {b_last}"
)
table_11

# %% [markdown]
# **Pitfall: naive `idxmax`.** Taking the first column with the maximum bid silently breaks every
# tie in favour of the column order (A before B before C):

# %%
naive = bids[list(BIDDERS)].idxmax(axis=1).value_counts().reindex(BIDDERS, fill_value=0)
pd.DataFrame(
    {
        "win % (idxmax)": 100 * naive / len(bids),
        "win % (main)": 100 * share_main,
        "difference (pp)": 100 * (naive / len(bids) - share_main),
    }
)

# %% [markdown]
# **Context (not the assignment's definition): wins per auction entered.** B takes part less
# often (and selectively, R9), so its share of all auctions also reflects how often it bids.

# %%
entered = bids[list(BIDDERS)].notna().sum()
pd.DataFrame(
    {
        "auctions entered": entered,
        "win % of auctions entered": 100 * wins / entered,
    }
)

# %% [markdown]
# **Result 1.1.** C wins most often (38.0 %), then A (35.8 %), then B (26.2 %). A random
# tie-break gives the same means (within 0.02 pp) with a seed-to-seed sd of about 0.4–0.5 pp;
# the ranking C > A > B holds in 997 of 1,000 seeds (A = C once, A > C twice) and B is last in
# all. A naive `idxmax` would hand all 86 ties involving A to A and swap A and C (40.3 % vs
# 34.3 %), so the tie rule matters. Part of B's low share comes from taking part less often
# (839 auctions vs 912 for A and 890 for C).
#
# **Note (R11): these are winners under the stated rule, not the ads that were shown.** In the
# data the shown ad is the top bid × click probability: it differs from the Part 1 winner in 453
# of the 1,000 auctions, and the shares become B 70.3 %, A 15.5 %, C 14.2 % (Part 2.3). B's low
# share here is not a sign that B loses in practice; its ads are clicked more often, and in the
# real allocation it wins most auctions.

# %% [markdown]
# ## 1.2 Price paid in each auction
#
# The price is the second-highest bid. Two special groups:
# - **ties (108 auctions):** the price equals the top bid (the second-highest bid *is* the tied
#   top bid), whoever wins;
# - **single bidder (42 auctions):** no second bid, so the price is 0 (decision R4).
#
# The full per-auction table is saved to `data/processed/part1_prices.csv` for 1.4 and 1.6.

# %%
group = np.select(
    [res["n_bidders"] == 1, res["n_tied"] >= 2], ["single bidder", "tie at top"], "regular"
)
res["group"] = group

# Invariants: price <= winning bid everywhere; price == top bid exactly in ties; 0 for single.
assert (res["price"] <= res["top_bid"]).all()
tie = res["group"] == "tie at top"
assert (res.loc[tie, "price"] == res.loc[tie, "top_bid"]).all()
assert (res.loc[res["group"] == "single bidder", "price"] == 0).all()
reg = res["group"] == "regular"
assert (res.loc[reg, "price"] < res.loc[reg, "top_bid"]).all()

prices_out = res[["time", "price", "top_bid", "second_bid", "n_bidders", "n_tied", *win_cols]]
prices_out.to_csv(DATA_PROCESSED / "part1_prices.csv")

pd.concat(
    [
        res["price"].describe().to_frame("all auctions").T,
        res.groupby("group")["price"].describe(),
    ]
)

# %% [markdown]
# A few example auctions, one of each kind:

# %%
examples = [res.index[res["group"] == g][0] for g in ["regular", "tie at top", "single bidder"]]
bids.loc[examples, list(BIDDERS)].join(res.loc[examples, ["price", "group", *win_cols]])

# %% [markdown]
# **The "winner's discount".** Under second-price rules the winner pays less than it bid; the gap
# (top bid − price) is the bidder's surplus if the bid equals its value (background: truthful
# bidding is a dominant strategy in a second-price auction).

# %%
multi = res["n_bidders"] >= 2
discount = (res["top_bid"] - res["price"])[multi]
pd.Series(
    {
        "mean top bid (≥2 bidders)": res.loc[multi, "top_bid"].mean(),
        "mean price (≥2 bidders)": res.loc[multi, "price"].mean(),
        "mean gap top bid − price": discount.mean(),
        "price / top bid, aggregate": res.loc[multi, "price"].sum()
        / res.loc[multi, "top_bid"].sum(),
    }
).to_frame("value")

# %% [markdown]
# **Result 1.2.** The median price is 13 and the mean 16.17 (range 0–103). Tied auctions are
# cheaper (median price 9 vs 14 in regular auctions), consistent with equal whole-number bids
# being more likely at low values. In auctions with ≥ 2 bidders the winner pays on aggregate
# 78.6 % of its bid.

# %% [markdown]
# ## 1.3 Seller's total revenue
#
# Revenue = the sum of the prices over all auctions. The 42 single-bidder auctions contribute 0
# by the rules as written, so the total is the same with or without them; the mean price per
# auction differs.

# %%
revenue = res["price"].sum()
pd.DataFrame(
    {
        "auctions": [len(res), int(multi.sum())],
        "total revenue": [revenue, res.loc[multi, "price"].sum()],
        "mean price per auction": [res["price"].mean(), res.loc[multi, "price"].mean()],
    },
    index=["all auctions (main answer)", "without single-bidder auctions"],
)

# %% [markdown]
# ### What if Seznam set a reserve price r? (seller's view, what-if)
#
# With a reserve r, bids below r lose. If the top bid is below r the slot is unsold (revenue 0;
# assumption: the seller's own value of an unsold slot is 0). Otherwise the winner pays
# max(second bid, r). Revenue(r) = revenue(0) + **gain** (prices lifted up to r, including the
# single-bidder auctions) − **loss** (auctions that become unsold).
#
# Assumptions and caveats:
# - Bids don't change with r. This is reasonable here because truthful bidding stays a dominant
#   strategy in a second-price auction with a reserve (background), but in practice advertisers
#   may react, or leave.
# - The best r is chosen on the same 1,000 auctions it is evaluated on, so its revenue is an
#   optimistic, in-sample number.
# - Bids within an auction are strongly correlated (N00 §4), so the textbook optimal-reserve result
#   (Myerson, which assumes independent values) is only a rough guide.

# %%
r_grid = np.arange(0, 61)  # bids are whole numbers, so integer r covers every distinct outcome
rows = []
for r in r_grid:
    out = run_auctions(bids, reserve=float(r))
    rows.append(
        {
            "r": r,
            "revenue": out["price"].sum(),
            "sold %": 100 * out["sold"].mean(),
            "gain": (out["price"] - res["price"])[out["sold"]].sum(),
            "loss": res.loc[~out["sold"], "price"].sum(),
        }
    )
reserve_curve = pd.DataFrame(rows).set_index("r")
assert np.allclose(
    reserve_curve["revenue"], revenue + reserve_curve["gain"] - reserve_curve["loss"]
)
assert reserve_curve.loc[0, "revenue"] == revenue

r_best = int(reserve_curve["revenue"].idxmax())

# Where does the gain at the best r come from?
out_best = run_auctions(bids, reserve=float(r_best))
delta = out_best["price"] - res["price"]  # unsold auctions: -price (the loss)
print(
    f"r = {r_best}: net change {delta.sum():+g}; single-bidder auctions {delta[~multi].sum():+g}, "
    f"auctions with >= 2 bidders {delta[multi].sum():+g} "
    f"(gain {delta[multi & out_best['sold']].sum():+g}, "
    f"loss {delta[multi & ~out_best['sold']].sum():+g})"
)
reserve_curve.loc[sorted({0, 2, r_best, 6, 10, 20, 30, 40, 60})].assign(
    **{"revenue vs r=0 (%)": lambda d: 100 * (d["revenue"] / revenue - 1)}
)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
ax1.plot(reserve_curve.index, reserve_curve["revenue"], color=BLUE, lw=2)
ax1.axhline(revenue, color="0.6", lw=1, ls="--")
ax1.annotate("no reserve (r = 0)", (60, revenue), ha="right", va="bottom", color="0.4")
ax1.plot(r_best, reserve_curve.loc[r_best, "revenue"], "o", color=BLUE, ms=8)
ax1.annotate(
    f"max at r = {r_best}",
    (r_best, reserve_curve.loc[r_best, "revenue"]),
    xytext=(8, 4),
    textcoords="offset points",
)
ax1.set(
    xlabel="reserve price r (bid units)",
    ylabel="total revenue (bid units)",
    title="Revenue over 1,000 train auctions",
)
ax2.plot(reserve_curve.index, reserve_curve["sold %"], color=BLUE, lw=2)
ax2.set(
    xlabel="reserve price r (bid units)",
    ylabel="auctions sold (%)",
    ylim=(0, 101),
    title="Share of slots sold",
)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
fig.tight_layout()

# %% [markdown]
# **Result 1.3.** Total revenue is **16,165** bid units over 1,000 auctions (16.17 per auction;
# 16.87 per auction with ≥ 2 bidders). Under the stated assumptions, a reserve price adds little:
# the best in-sample r = 4 gives +155 (+0.96 %). All of the net gain comes from the 42
# single-bidder auctions (+160); in the other auctions the higher prices (+25) don't cover the
# slots left unsold (−30). From r = 7 on, revenue falls below the no-reserve level. With two or
# more bidders, competition already sets the price; a small floor only helps when a bidder is
# alone.
#
# **Note (R13): 16,165 is the revenue under the stated rules, not the seller's real income.** It
# assumes every winner pays its price once per auction. In the data, bids are per click and the
# winner pays only on a click; only 380 of the 1,000 auctions got one. Under the actual online
# rules the realized revenue is **4,548.17** (Part 2.5). The two totals are in different units and
# shouldn't be compared directly. The same goes for the reserve: with per-click bids the sensible
# floor is on bid × click probability, and Part 2.5 repeats the what-if that way (best r gives
# +0.86 %, again almost all from single-bidder auctions, so the conclusion holds).

# %% [markdown]
# ## 1.4 Which probability distribution do the prices follow?
#
# From the seller's point of view the price of one auction is a random variable. It is a
# **mixture**:
# - a point mass at 0: the single-bidder auctions (42 of 1,000), where the price is 0 by the rules;
# - a continuous part: the 958 auctions with ≥ 2 bidders. The candidate distributions are fitted
#   to this part only.
#
# Candidates (all positive, right-skewed; location fixed at 0): log-normal (the bids look roughly
# log-normal, N00 §3), gamma, Weibull, and exponential as a simple baseline. Parameters by maximum
# likelihood; compared by AIC.
#
# Prices are whole numbers, so a plain KS test would give wrong p-values (ties). The fit is
# therefore also checked on binned counts: the probability of price k is F(k + 0.5) − F(k − 0.5),
# compared with the observed counts by a chi-square test. Because the parameters are fitted on the
# unbinned data, the exact reference distribution of the statistic lies between χ² with
# bins − 1 − k and bins − 1 degrees of freedom (Chernoff–Lehmann; background), so both p-values
# are shown.
#
# Background: the price is the second-highest of 2–3 correlated bids, so even if the bids were
# exactly log-normal, the price would not be. Any fit here is an approximation.

# %%
p_zero = (res["price"] == 0).mean()
pos = res.loc[res["price"] > 0, "price"].to_numpy()
assert len(pos) == multi.sum() == 958  # every auction with >= 2 bidders has a positive price

CANDIDATES = {
    "log-normal": stats.lognorm,
    "gamma": stats.gamma,
    "Weibull": stats.weibull_min,
    "exponential": stats.expon,
}
fits = {name: dist.fit(pos, floc=0) for name, dist in CANDIDATES.items()}


def binned_probs(dist, params, starts):
    """Probabilities of whole-number bins [starts[i], starts[i+1]), the last one open-ended.

    Continuity correction: whole-number price k covers [k - 0.5, k + 0.5) of the continuous fit.
    Normalised to sum to 1, i.e. conditional on price >= starts[0] (the mass below is tiny).
    """
    cdf = np.append(dist.cdf(np.asarray(starts, dtype=float) - 0.5, *params), 1.0)
    probs = np.diff(cdf)
    return probs / probs.sum()


# Bins: consecutive whole-number ranges with at least 20 observed prices each; a short remainder
# at the top is merged into the last bin.
values, counts = np.unique(pos, return_counts=True)
starts, acc = [int(values[0])], 0
for v, c in zip(values, counts, strict=True):
    acc += c
    if acc >= 20:
        starts.append(int(v) + 1)
        acc = 0
if acc < 20:
    starts.pop()
observed = np.histogram(pos, bins=[*starts, np.inf])[0]
assert observed.sum() == len(pos) and observed.min() >= 20

rows = []
for name, dist in CANDIDATES.items():
    params = fits[name]
    k = len(params) - 1  # loc was fixed, not estimated
    loglik = dist.logpdf(pos, *params).sum()
    expected = binned_probs(dist, params, starts) * len(pos)
    chi2 = ((observed - expected) ** 2 / expected).sum()
    dof = len(observed) - 1 - k
    rows.append(
        {
            "distribution": name,
            "scipy params (shape…, loc, scale)": tuple(round(p, 3) for p in params),
            "log-likelihood": loglik,
            "AIC": 2 * k - 2 * loglik,
            "chi2 (binned)": chi2,
            "bins": len(observed),
            "chi2 p (df = bins−1−k)": stats.chi2.sf(chi2, dof),
            "chi2 p (df = bins−1)": stats.chi2.sf(chi2, dof + k),
        }
    )
fit_table = pd.DataFrame(rows).set_index("distribution").sort_values("AIC")
fit_table["ΔAIC"] = fit_table["AIC"] - fit_table["AIC"].min()
print(f"point mass at 0: {p_zero:.3f} ({(res['price'] == 0).sum()} auctions)")
fit_table

# %%
best = fit_table.index[:2].tolist()
COLORS = {
    "log-normal": "#257de0",
    "gamma": "#f47230",
    "Weibull": "#00b894",
    "exponential": "#f2a600",
}

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
ax = axes[0]
ax.hist(pos, bins=np.arange(0.5, pos.max() + 1.5, 2), density=True, color="0.8", label="observed")
x = np.linspace(0.5, pos.max(), 400)
for name, dist in CANDIDATES.items():
    ax.plot(x, dist.pdf(x, *fits[name]), color=COLORS[name], lw=2, label=name)
ax.set(
    xlabel="price (bid units)",
    ylabel="density",
    title="Prices, auctions with ≥ 2 bidders",
    xlim=(0, 80),
)
ax.legend(frameon=False)

for ax, name in zip(axes[1:], best, strict=True):
    q = (np.arange(1, len(pos) + 1) - 0.5) / len(pos)
    theo = CANDIDATES[name].ppf(q, *fits[name])
    ax.plot(theo, np.sort(pos), "o", ms=3, color=COLORS[name], alpha=0.6)
    lim = [0, max(theo.max(), pos.max()) * 1.02]
    ax.plot(lim, lim, color="0.5", lw=1, ls="--")
    ax.set(
        xlabel=f"{name} quantile (bid units)",
        ylabel="observed price quantile (bid units)",
        title=f"Q–Q plot: {name}",
        xlim=lim,
        ylim=lim,
    )
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

# %% [markdown]
# **Log scale.** If prices are log-normal, log(price) is normal; a Q–Q plot of log(price) against
# the normal shows where the fit bends (tails).

# %%
fig, ax = plt.subplots(figsize=(5, 4))
stats.probplot(np.log(pos), dist="norm", plot=ax)
ax.get_lines()[0].set(color="#257de0", markersize=3, alpha=0.6)
ax.get_lines()[1].set(color="0.5", lw=1, ls="--")
ax.set(
    xlabel="standard normal quantile", ylabel="log(price)", title="Q–Q plot: log(price) vs normal"
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
pd.Series(
    {
        "skewness of log(price)": stats.skew(np.log(pos)),
        "excess kurtosis of log(price)": stats.kurtosis(np.log(pos)),
    }
).to_frame("value")

# %% [markdown]
# **Result 1.4.** The price is a mixture: a point mass at 0 with probability 0.042 (single
# bidder) and, otherwise, approximately **log-normal** with σ = 0.73 and median 13.0. Log-normal
# beats gamma by 64 AIC points and is the only candidate the binned χ² test does not reject
# (p = 0.68 or 0.77, depending on the degrees of freedom); log(price) is nearly symmetric. The
# log-normal's upper tail is slightly too heavy: the largest 3–4 prices lie below the Q–Q diagonal.
# Gamma, Weibull and exponential are rejected under either χ² reference. Caveat: the fit is
# in-sample.

# %% [markdown]
# ## 1.5 Which bidder has the highest and the lowest willingness to pay?
#
# **What we measure.** Background: in a second-price auction, bidding one's true value is a
# dominant strategy (Vickrey), so the **bid** is the natural measure of willingness to pay (WTP).
# The *price paid* is set by the other bidders, and the *win rate* also depends on how often a
# bidder takes part, so neither measures WTP.
#
# **Why not just average the bids.** B skips cheap auctions (N00 §2, R9), so per-bidder averages
# compare different sets of auctions. The fair comparison is **within the same auction**: the
# auction fixes the value of the slot, and we compare how much each bidder bids for it.
#
# - **Main measure:** regression log(bid) = auction effect + bidder effect. The bidder effect
#   reads as "X bids p % more than Y in the same auction". Uses every auction with ≥ 2 bidders.
#   Standard errors clustered by auction.
# - **Checks:** the same in bid units (additive instead of proportional); mean and median bid on
#   the auctions where all three bid; pairwise "who bids more" on shared auctions.
# - **For contrast:** the naive per-bidder means.

# %%
long = bids_to_long(bids.reset_index())
long = long[long["auction_id"].map(res["n_bidders"]) >= 2].copy()
long["log_bid"] = np.log(long["bid"])
assert long.groupby("auction_id").size().min() >= 2
print(f"{len(long)} bids in {long['auction_id'].nunique()} auctions with >= 2 bidders")

cluster = {"groups": long["auction_id"].to_numpy()}
fe_log = smf.ols("log_bid ~ C(bidder_id) + C(auction_id)", data=long).fit(
    cov_type="cluster", cov_kwds=cluster
)
fe_lvl = smf.ols("bid ~ C(bidder_id) + C(auction_id)", data=long).fit(
    cov_type="cluster", cov_kwds=cluster
)


def bidder_contrasts(fit, log_scale):
    """Pairwise bidder differences (X minus Y) with 95 % CIs; in % if log_scale, else bid units.

    A is the reference level, so A's effect is 0 and each contrast is a vector over the
    B and C coefficients.
    """
    names = list(fit.params.index)
    out = []
    for x, y in [("B", "A"), ("C", "A"), ("C", "B")]:
        vec = np.zeros(len(names))
        for bidder, sign in ((x, 1), (y, -1)):
            if bidder != "A":
                vec[names.index(f"C(bidder_id)[T.{bidder}]")] = sign
        test = fit.t_test(vec)
        est = float(np.squeeze(test.effect))
        lo, hi = test.conf_int()[0]
        if log_scale:
            est, lo, hi = (100 * (np.exp(v) - 1) for v in (est, lo, hi))
        out.append(
            {
                "comparison": f"{x} vs {y}",
                "estimate": est,
                "95% CI low": lo,
                "95% CI high": hi,
                "p-value": float(np.squeeze(test.pvalue)),
            }
        )
    return pd.DataFrame(out).set_index("comparison")


fe_table = pd.concat(
    {
        "log model: % difference in the same auction": bidder_contrasts(fe_log, True),
        "level model: bid-unit difference in the same auction": bidder_contrasts(fe_lvl, False),
    }
)
fe_table

# %% [markdown]
# **Check: the auctions where all three bid** (same set of auctions for everyone), and the mean
# rank of each bidder's bid within the auction (1 = highest; ties share the average rank).

# %%
all3 = bids.loc[res["n_bidders"] == 3, list(BIDDERS)]
ranks = all3.rank(axis=1, ascending=False)
naive_means = bids[list(BIDDERS)].mean()
pd.DataFrame(
    {
        "naive mean bid (all auctions entered)": naive_means,
        "auctions entered": bids[list(BIDDERS)].notna().sum(),
        f"mean bid, all-three auctions (n={len(all3)})": all3.mean(),
        "median bid, all-three auctions": all3.median(),
        "mean rank, all-three auctions": ranks.mean(),
    }
)

# %% [markdown]
# **Check: pairwise, on the auctions both bidders entered.** Share of those auctions where X bids
# more than Y (equal bids count as half). Sign test on the auctions without a tie.

# %%
rows = []
for x, y in [("A", "B"), ("A", "C"), ("C", "B")]:
    both = bids[[x, y]].dropna()
    more, less = (both[x] > both[y]).sum(), (both[x] < both[y]).sum()
    rows.append(
        {
            "pair": f"{x} vs {y}",
            "shared auctions": len(both),
            "share X bids more (ties = ½)": (more + 0.5 * (len(both) - more - less)) / len(both),
            "median ratio X / Y": (both[x] / both[y]).median(),
            "sign test p-value": stats.binomtest(int(more), int(more + less)).pvalue,
        }
    )
pd.DataFrame(rows).set_index("pair")

# %% [markdown]
# **Angle: is B's gap the same in cheap and expensive auctions?** On the all-three auctions, each
# bidder's bid relative to the auction's geometric mean bid (so the three sum to 0 on the log
# scale), averaged within quintiles of the auction's mean bid.

# %%
log3 = np.log(all3)
rel = log3.sub(log3.mean(axis=1), axis=0)
level_q = pd.qcut(all3.mean(axis=1), 5, labels=[f"Q{i}" for i in range(1, 6)])
by_q = (100 * (np.exp(rel.groupby(level_q, observed=True).mean()) - 1)).round(1)
by_q.index.name = "auction value quintile (mean bid)"
by_q.columns = [f"{b}: % vs auction geometric mean" for b in BIDDERS]
by_q

# %% [markdown]
# **Result 1.5.** **B has the lowest willingness to pay**: in the same auction B bids about 5 %
# less than A, and C bids about 7.7 % more than B (both significant). B's gap is clear in the
# middle and upper value quintiles (−2.6 % to −5.7 % against the auction's geometric mean in
# Q2–Q5) but almost vanishes in the cheapest quintile (−0.8 %); a possible reading, not tested, is
# that B enters cheap auctions only when it values them more (selective entry, R9). **C has the
# highest**, but its lead over A (about +2 %) is not statistically significant (p = 0.15), so A
# and C are close. The naive means rank B *second* (17.86, above A's
# 17.66) only because B skips the cheap auctions: comparing within the same auctions reverses that.
#
# Angles and assumptions:
# - *Bid = WTP* rests on truthful bidding, which is optimal in a one-shot second-price auction.
#   With budgets or pacing (common in ad systems) bids can be shaded, and B's lower bids would
#   then partly reflect strategy rather than value.
# - The within-auction comparison conditions on taking part. If B's absence from cheap auctions is
#   read as "WTP too low to bother", that points the same way: B is lowest either way.
# - **Per click vs per impression (R17):** see the next cell. The ranking above is per click.

# %% [markdown]
# ### Willingness to pay per click vs per impression (looking ahead to Part 2)
#
# Part 2 shows that the bids are **per click**: an advertiser pays only when its ad is clicked.
# So the bid measures WTP *per click*. What an impression (the slot itself) is worth to an
# advertiser is the bid times the chance of a click, **bid × prob**, the "online bid" of Part 2.
# Same within-auction regression as above, now on log(bid × prob). The click probability `prob`
# comes from `features_train.csv` (another model's estimate, calibrated on the ads that were shown,
# N01 §6).
#
# Background: within an auction, log(bid × prob) = log(bid) + log(prob), so the bidder effect per
# impression is the per-click effect plus each bidder's typical log click probability.

# %%
feats = load_features("train")[["auction_id", "bidder_id", "prob"]]
long_imp = long.merge(feats, on=["auction_id", "bidder_id"], how="left", validate="1:1")
assert len(long_imp) == len(long) and long_imp["prob"].notna().all()
long_imp["log_value"] = np.log(long_imp["bid"] * long_imp["prob"])

fe_imp = smf.ols("log_value ~ C(bidder_id) + C(auction_id)", data=long_imp).fit(
    cov_type="cluster", cov_kwds={"groups": long_imp["auction_id"].to_numpy()}
)
all3_imp = long_imp[long_imp["auction_id"].isin(all3.index)]
pd.concat(
    {
        "per click: log(bid), % difference": bidder_contrasts(fe_log, True),
        "per impression: log(bid × prob), % difference": bidder_contrasts(fe_imp, True),
    }
)

# %%
pd.DataFrame(
    {
        "mean prob": long_imp.groupby("bidder_id")["prob"].mean(),
        f"mean bid, all-three auctions (n={len(all3)})": all3.mean(),
        "mean bid × prob, all-three auctions": all3_imp.assign(v=lambda d: d["bid"] * d["prob"])
        .groupby("bidder_id")["v"]
        .mean(),
    }
)

# %% [markdown]
# **Result 1.5, per impression.** The ranking **reverses**. Per impression, **B has by far the
# highest willingness to pay**: in the same auction B's bid × prob is 60.7 % above A's (95 % CI
# 55.5–66.0) and C's is 38.7 % below B's. A and C can't be told apart (C vs A −1.5 %, CI −4.5 to
# +1.5, p = 0.32), so they share the lowest place. The reason is the click probability: B bids
# 5 % less per click, but its ads are clicked far more often (mean prob 0.43 vs 0.26 and 0.25), and
# that outweighs the lower bid many times over. The all-three auctions give the same picture: mean
# bid × prob B 7.68 vs A 4.74 and C 4.66.
#
# **Which answer to give.** Part 1 defines the values in the table as bids, so the answer *as
# asked* is the per-click one: **B lowest, C highest (not significantly above A)**. But "how much
# is the slot worth to the advertiser" is the per-impression question, and there **B is highest**
# and A and C are lowest. For the seller, who is paid per click, the per-impression value is what
# drives revenue and the online ranking in Part 2. Caveat: the per-impression value uses `prob`,
# another model's estimate. It is calibrated on the ads that were shown (N01 §6), which supports
# it, but it can't be checked for the ads that weren't shown.

# %% [markdown]
# ## 1.6 Price over time
#
# The training auctions cover **one day only, 2022-01-01 02:10 – 23:59** (N00 §1). On one day a
# trend can't be told apart from a daily cycle, so this section describes the pattern; it doesn't
# claim either. Individual prices are noisy (log-normal, 1.4), so the plot adds a centred rolling
# median with the 25–75 % band over a 1-hour window. Zero prices (single bidder) are marked
# separately and included in the rolling statistics, because they are part of the seller's price.

# %%
ts = res.set_index("time").sort_index()
roll = ts["price"].rolling("60min", center=True)
band = pd.DataFrame(
    {"median": roll.median(), "q25": roll.quantile(0.25), "q75": roll.quantile(0.75)}
)

print(f"rolling median ranges from {band['median'].min():g} to {band['median'].max():g}")

fig, ax = plt.subplots(figsize=(12, 4))
nonzero = ts["price"] > 0
ax.scatter(
    ts.index[nonzero], ts.loc[nonzero, "price"], s=8, color="0.7", label="price (one auction)"
)
ax.scatter(
    ts.index[~nonzero],
    ts.loc[~nonzero, "price"],
    s=14,
    marker="x",
    color="0.3",
    label="price 0 (single bidder)",
)
ax.fill_between(
    band.index, band["q25"], band["q75"], color=BLUE, alpha=0.2, lw=0, label="rolling 25–75 % (1 h)"
)
ax.plot(band.index, band["median"], color=BLUE, lw=2, label="rolling median (1 h)")
ax.set(
    xlabel="time on 2022-01-01 (hh:mm)",
    ylabel="price (bid units)",
    title="Price paid per auction over time (train, 1,000 auctions)",
)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=4, loc="upper left")
fig.tight_layout()

# %% [markdown]
# **Hourly summary.** Number of auctions, median price and share of single-bidder auctions per
# hour, with the hourly mean of `feature_2` (constant within an auction, R5; in N01 it follows a
# smooth daily curve) as context.

# %%
feats = load_features("train")
f2 = feats.groupby("auction_id")["feature_2"].agg(["first", "nunique"])
assert (f2["nunique"] == 1).all() and f2.index.equals(res.index.sort_values())
res["feature_2"] = f2["first"]

hourly = res.groupby(res["time"].dt.hour).agg(
    auctions=("price", "size"),
    median_price=("price", "median"),
    mean_price=("price", "mean"),
    single_bidder_share=("n_bidders", lambda n: (n == 1).mean()),
    mean_feature_2=("feature_2", "mean"),
)
hourly.index.name = "hour"
hourly

# %%
rho_time = stats.spearmanr(res["time"].astype("int64"), res["price"])
rho_f2 = stats.spearmanr(res["feature_2"], res["price"])
rho_hourly = stats.spearmanr(hourly["mean_feature_2"], hourly["median_price"])
p_sorted = res.sort_values("time")["price"].to_numpy()
rho_lag1 = stats.spearmanr(p_sorted[1:], p_sorted[:-1])
pd.DataFrame(
    {
        "Spearman rho": [
            rho_time.statistic,
            rho_lag1.statistic,
            rho_f2.statistic,
            rho_hourly.statistic,
        ],
        "p-value": [rho_time.pvalue, rho_lag1.pvalue, rho_f2.pvalue, rho_hourly.pvalue],
        "n": [len(res), len(res) - 1, len(res), len(hourly)],
    },
    index=[
        "price vs time (per auction)",
        "price vs previous auction's price (lag 1)",
        "price vs feature_2 (per auction)",
        "hourly median price vs hourly mean feature_2",
    ],
)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
ax1.bar(hourly.index, hourly["auctions"], color=BLUE, width=0.8)
ax1.set(xlabel="hour of day", ylabel="auctions per hour", title="Auction count per hour")
ax2.scatter(hourly["mean_feature_2"], hourly["median_price"], color=BLUE, s=30)
for h, row in hourly.iterrows():
    ax2.annotate(
        f"{h}h",
        (row["mean_feature_2"], row["median_price"]),
        xytext=(3, 3),
        textcoords="offset points",
        fontsize=8,
        color="0.4",
    )
ax2.set(
    xlabel="hourly mean feature_2 (unitless)",
    ylabel="hourly median price (bid units)",
    title="Hourly median price vs feature_2",
)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

# %% [markdown]
# **Timing of the auctions.** The auction count per hour is almost constant, so the gaps between
# consecutive auctions are checked directly, over train and test together.

# %%
both_splits = pd.concat([load_bids("test"), load_bids("train")]).sort_values("time")
gaps = both_splits["time"].diff().dt.total_seconds().dropna()
pd.Series(
    {
        "auctions (test + train)": len(both_splits),
        "min gap (s)": gaps.min(),
        "max gap (s)": gaps.max(),
        "mean gap (s)": gaps.mean(),
        "24 h / number of auctions (s)": 86_400 / len(both_splits),
    }
).to_frame("value")

# %% [markdown]
# **Result 1.6.** The price shows **no trend and no visible daily pattern** over 02:10–23:59.
# The 1-hour rolling median stays between 8 and 17 and the hourly medians between 10.5 and 16.
# The per-auction Spearman correlation with time is 0.017 (p = 0.59), and consecutive prices are
# not correlated (lag 1: −0.03, p = 0.35). Single-bidder zeros are spread over the whole day. The
# price is also unrelated to `feature_2` (Spearman 0.015 per auction; 0.04 on the 22 hourly
# means), although `feature_2` follows a clear daily curve, so the daily context doesn't move the
# bids; whether it moves click probabilities is a Part 2 question. From the seller's view the
# price behaves like independent draws from one distribution, which supports pooling all auctions
# in 1.4.
#
# The auctions arrive on a regular clock (one every 78–79 s), consistent with 1,100 auctions spread
# evenly over 24 h. This looks like simulated data and supports reading test (00:00–02:09) and
# train (02:10–23:59) as one continuous day (R1, R6).
#
# Caveats: one day only, so a slow trend or a weekly cycle can't be detected; the p-values assume
# independent auctions.
