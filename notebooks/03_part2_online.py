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
# # 03 — Part 2: online auctions
#
# Data: `bids_train.csv` joined 1:1 with `features_train.csv` on (auction_id, bidder_id), giving
# one row per auction × participating bidder (2,641 rows). Each row has the bid, `feature_1`,
# `feature_2`, the other model's click probability `prob`, and `click`.
#
# In online auctions the ranking is by **online bid = bid × prob**, and the winner pays only on a
# click. Exploration findings reused here are cited as N01 §n (`notebooks/01_explore_features.py`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit, logit

from seznam_mlr.auction import run_auctions, run_online_auctions
from seznam_mlr.data import BIDDERS, bids_to_long, join_bids_features, load_bids, load_features

pd.set_option("display.width", 120)
pd.set_option("display.precision", 3)
COLORS = {"A": "#257de0", "B": "#e0711f", "C": "#2a9d55"}  # one colour per bidder, fixed

bids = load_bids("train")
j = join_bids_features(bids_to_long(bids), load_features("train"))
j["logit_prob"] = logit(j["prob"])

# Sanity checks against the exploration (N01 §1, §6)
assert len(j) == 2641 and j["auction_id"].nunique() == 1000
assert not j.duplicated(["auction_id", "bidder_id"]).any()
assert j["prob"].between(0, 1, inclusive="neither").all()
j.head(3)

# %% [markdown]
# ## 2.1 What do factors 1 and 2 capture?
#
# Plan: (1) where each factor varies (auction, bidder, time) and whether it relates to the bid;
# (2) how each factor moves the click probability `prob`, by decomposing logit(prob);
# (3) a check against the real clicks, independent of the other model; (4) what each factor
# does to the auction (does it change who wins?).
#
# ### 2.1.1 Structure: where does each factor vary?

# %%
auc = j.groupby("auction_id").agg(
    time=("time", "first"),
    f2_range=("feature_2", lambda s: s.max() - s.min()),
    feature_2=("feature_2", "first"),
    n_bidders=("bidder_id", "size"),
    mean_bid=("bid", "mean"),
)


def r2_between(y: pd.Series, groups: pd.Series) -> float:
    """Share of the variance of y explained by group means (one-way R²)."""
    return 1 - ((y - y.groupby(groups).transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rows = []
for f in ["feature_1", "feature_2"]:
    rows.append(
        {
            "factor": f,
            "R² by auction": r2_between(j[f], j["auction_id"]),
            "R² by bidder": r2_between(j[f], j["bidder_id"]),
            "Spearman with time": stats.spearmanr(j[f], j["time"].astype("int64")).statistic,
            "Spearman with bid (pooled)": stats.spearmanr(j[f], j["bid"]).statistic,
        }
    )
structure = pd.DataFrame(rows).set_index("factor")
print(f"feature_2 constant within every auction: {(auc['f2_range'] == 0).all()}")
print(
    "feature_1 by bidder (mean, std):",
    j.groupby("bidder_id")["feature_1"].agg(["mean", "std"]).round(3).to_dict("index"),
)
print(
    f"feature_2 vs auction mean bid: Spearman {stats.spearmanr(auc['feature_2'], auc['mean_bid']).statistic:.3f} "
    f"(p = {stats.spearmanr(auc['feature_2'], auc['mean_bid']).pvalue:.2f}); "
    f"vs number of bidders: {stats.spearmanr(auc['feature_2'], auc['n_bidders']).statistic:.3f} "
    f"(p = {stats.spearmanr(auc['feature_2'], auc['n_bidders']).pvalue:.2f})"
)
structure

# %% [markdown]
# **Finding (structure).** The two factors live at different levels.
# - **feature_2 is a property of the auction** (the impression): auction explains 100 % of its
#   variance and the bidder ~0 %. It varies over the day (the daily curve of N01 §2, Spearman with
#   time −0.26) and is unrelated to the bids (auction mean bid ρ = −0.006, p = 0.84) and to the
#   number of bidders (ρ = 0.001, p = 0.97).
# - **feature_1 is a property of the ad / advertiser**: the bidder explains 94 % of its variance
#   (means A 1.00, B 2.00, C 1.50, std ≈ 0.10 each). It doesn't vary with time (ρ = −0.01) and is
#   unrelated to the bid (ρ = 0.002).

# %% [markdown]
# ### 2.1.2 How the factors move the click probability
#
# N01 §4 found logit(prob) ≈ linear in feature_1, feature_2 and the bidder (R² 0.9987, with one
# common feature_1 slope and bidder intercepts). Here three specifications are compared, the last
# one letting each bidder have its own intercept and slopes.

# %%
fits = {
    "f1 + f2": smf.ols("logit_prob ~ feature_1 + feature_2", j).fit(),
    "f1 + f2 + bidder": smf.ols("logit_prob ~ feature_1 + feature_2 + C(bidder_id)", j).fit(),
    "per-bidder intercepts and slopes": smf.ols(
        "logit_prob ~ C(bidder_id) + C(bidder_id):feature_1 + C(bidder_id):feature_2 - 1", j
    ).fit(),
}
for name, fit in fits.items():
    print(f"\n{name}: R² = {fit.rsquared:.6f}, max |residual| = {fit.resid.abs().max():.2e}")
    print(fit.params.to_string(float_format=lambda x: f"{x:.6f}"))

# %% [markdown]
# The last specification fits **exactly** (residuals at floating-point precision) with round
# coefficients. So `prob` was generated by a known formula, which is checked directly:
#
# $$\text{prob} = \sigma\big(-10 + 4\cdot\text{feature\_2} + w_\text{bidder}\cdot\text{feature\_1}\big),
# \qquad w_A = 0.2,\; w_B = 0.5,\; w_C = 0.1,$$
#
# where σ is the logistic function. The intercept and the feature_2 weight are the same for every
# bidder; only the feature_1 weight differs.

# %%
W1 = {"A": 0.2, "B": 0.5, "C": 0.1}
w1 = j["bidder_id"].map(W1)
formula_prob = expit(-10 + 4 * j["feature_2"] + w1 * j["feature_1"])
max_err = (formula_prob - j["prob"]).abs().max()
print(f"max |prob − formula| = {max_err:.1e}")
assert max_err < 1e-12

# %% [markdown]
# The common-slope model of N01 (`f1 + f2 + bidder`) was therefore a slight misspecification: the
# "bidder effect" it found (B +0.53, C −0.19 vs A) is the per-bidder weight of feature_1
# projected onto intercepts. There is **no separate bidder effect**: the advertisers differ only
# through w · feature_1.
#
# Size of each part on the logit scale: the per-ad term w · feature_1 (its bidder-level mean and
# the variation around it) and the per-auction term 4 · feature_2.

# %%
f1_term = w1 * j["feature_1"]
f1_term_mean = f1_term.groupby(j["bidder_id"]).transform("mean")
parts = pd.DataFrame(
    {
        "w·feature_1: bidder mean": f1_term_mean,
        "w·feature_1: within bidder": f1_term - f1_term_mean,
        "4·feature_2": 4 * j["feature_2"],
    }
)
decomp = pd.DataFrame({"std on logit scale": parts.std()})
decomp["share of var(logit prob)"] = parts.var() / j["logit_prob"].var()
print(decomp.round(4).to_string())
print("(shares sum to ≈ 1 up to small correlations between the parts)")

per_bidder = j.groupby("bidder_id").agg(
    mean_feature_1=("feature_1", "mean"),
    std_feature_1=("feature_1", "std"),
    mean_prob=("prob", "mean"),
)
per_bidder["w"] = pd.Series(W1)
per_bidder["mean w·feature_1"] = f1_term.groupby(j["bidder_id"]).mean()
per_bidder["Δlogit per +1 std of feature_1"] = per_bidder["w"] * per_bidder["std_feature_1"]
per_bidder

# %%
f2_lo, f2_hi = auc["feature_2"].quantile([0.05, 0.95])
print(
    f"feature_2, 5th → 95th percentile of auctions: {f2_lo:.3f} → {f2_hi:.3f}; "
    f"Δlogit = {4 * (f2_hi - f2_lo):.3f}, odds ratio = {np.exp(4 * (f2_hi - f2_lo)):.2f}"
)
for b in BIDDERS:  # what this swing means in probability, at each bidder's typical feature_1
    t = W1[b] * per_bidder.loc[b, "mean_feature_1"]
    print(f"  {b}: prob {expit(-10 + 4 * f2_lo + t):.3f} → {expit(-10 + 4 * f2_hi + t):.3f}")

# %% [markdown]
# Picture: each factor's term against the factor, after removing the other term. The left panel
# shows three lines through the origin with slopes 0.2, 0.5 and 0.1; the right panel one line
# with slope 4.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for b in BIDDERS:
    x = j["bidder_id"] == b
    axes[0].scatter(
        j.loc[x, "feature_1"],
        (j["logit_prob"] + 10 - 4 * j["feature_2"])[x],
        s=4,
        alpha=0.5,
        color=COLORS[b],
        label=f"{b} (w = {W1[b]})",
    )
axes[0].set(
    xlabel="feature_1 (unitless)",
    ylabel="logit(prob) + 10 − 4·feature_2",
    title="feature_1 term: slope differs by bidder",
)
axes[0].legend(title="bidder")
axes[1].scatter(j["feature_2"], j["logit_prob"] + 10 - f1_term, s=4, alpha=0.4, color="#555555")
axes[1].set(
    xlabel="feature_2 (unitless)",
    ylabel="logit(prob) + 10 − w·feature_1",
    title="feature_2 term: same slope (4) for all bidders",
)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Finding (effect on prob).** `prob` is exactly σ(−10 + 4·feature_2 + w·feature_1) with
# w = 0.2 / 0.5 / 0.1 for A / B / C (max error 3e-16).
# - **The advertiser level of w·feature_1 is the largest part**: 67 % of the variance of
#   logit(prob). Its mean is A 0.20, B 1.00, C 0.15, which is why B's ads are clicked most (mean
#   prob B 0.43 vs A 0.26, C 0.25). feature_1 alone is **not comparable across advertisers**: C
#   has a higher feature_1 than A (1.50 vs 1.00) but a lower term (0.15 vs 0.20), because C's
#   weight is half of A's.
# - **Within one advertiser, feature_1 barely matters**: +1 std moves the logit by 0.01–0.05
#   (0.5 % of the variance).
# - **feature_2 is the second part** (32 %). It has the same weight for everyone: from the 5th to
#   the 95th percentile of auctions (2.04 → 2.26) the odds of a click rise ×2.33, e.g. A 0.16 →
#   0.31, B 0.30 → 0.51.
#
# The common-slope model of N01 §4 (R² 0.9987) was a near miss: its "bidder effect" is the
# per-bidder weight of feature_1 in disguise.

# %% [markdown]
# ### 2.1.3 Check against the real clicks
#
# The formula describes the other model, not necessarily how users click. Two checks on the
# **displayed ads only** (the top online bid in each auction, N01 §6), because losers can't be
# clicked:
#
# 1. a logistic regression of `click` on the factors: do they predict clicks at all?
# 2. the same with logit(prob) as an **offset**: do the factors explain clicks *beyond* prob? If
#    prob captures the factors correctly, the extra coefficients should be ≈ 0.
#
# Caveat: the displayed ads were selected using `prob`, so the sample is not random. This mostly
# concerns feature_1 and the bidder, which decide the ranking. feature_2 is shared by all ads in an
# auction. With 1,000 displayed ads (380 clicks), per-bidder slopes of feature_1 can't be
# estimated precisely, so the checks use a common slope.

# %%
j["online_bid"] = j["bid"] * j["prob"]
shown = j[j["online_bid"] == j.groupby("auction_id")["online_bid"].transform("max")].copy()
assert len(shown) == 1000 and shown["click"].sum() == 380  # one displayed ad per auction (N01 §6)
print(
    f"displayed ads: {len(shown)} (by bidder {shown['bidder_id'].value_counts().to_dict()}), clicks: {shown['click'].sum()}"
)

click_fit = smf.logit("click ~ feature_1 + feature_2 + C(bidder_id)", shown).fit(disp=0)
offset_fit = smf.glm(
    "click ~ feature_1 + feature_2 + C(bidder_id)",
    shown,
    family=sm.families.Binomial(),
    offset=shown["logit_prob"],
).fit()
tab = []
for name, fit in {
    "click ~ factors": click_fit,
    "click ~ offset(logit prob) + factors": offset_fit,
}.items():
    ci = fit.conf_int()
    tab.append(
        pd.DataFrame(
            {"coef": fit.params, "95% CI low": ci[0], "95% CI high": ci[1], "p": fit.pvalues}
        ).assign(model=name)
    )
tab = pd.concat(tab).set_index("model", append=True).swaplevel()
lr_stat = 2 * (
    offset_fit.llf
    - smf.glm("click ~ 1", shown, family=sm.families.Binomial(), offset=shown["logit_prob"])
    .fit()
    .llf
)
print(
    f"Offset model, joint test that all extra coefficients except the intercept are 0: "
    f"LR = {lr_stat:.2f}, df = 4, p = {stats.chi2.sf(lr_stat, 4):.2f}"
)
tab

# %% [markdown]
# A model-free view of the feature_2 effect: the click rate of the displayed ads by feature_2
# quintile, next to the mean `prob` of the same ads.

# %%
shown["f2_q"] = pd.qcut(shown["feature_2"], 5, labels=[f"Q{i}" for i in range(1, 6)])
by_q = shown.groupby("f2_q", observed=True).agg(
    f2_mean=("feature_2", "mean"),
    n=("click", "size"),
    click_rate=("click", "mean"),
    mean_prob=("prob", "mean"),
)
by_q["95% CI ±"] = 1.96 * np.sqrt(by_q["click_rate"] * (1 - by_q["click_rate"]) / by_q["n"])
by_q

# %% [markdown]
# **Finding (clicks).** The real clicks confirm the **feature_2** effect independently of `prob`:
# coefficient 4.5 (95 % CI 2.5–6.6, p = 2e-5), consistent with the 4.0 in prob. The click rate
# rises from 0.235 in the lowest feature_2 quintile to 0.39–0.44 in the others. Per quintile, the
# click rate matches mean prob within the 95 % CI except Q2 (0.435 vs 0.346). One miss in five is
# compatible with chance at the 95 % level.
#
# **feature_1 and the bidder** can't be confirmed separately from clicks: their CIs are wide
# (feature_1 0.9, CI −0.4 to 2.2). Within a bidder feature_1 hardly varies, and B takes 703 of the
# 1,000 displayed ads, so the sample has little to separate them. Their joint effect is already
# visible as the per-bidder calibration of N01 §6.
#
# **With logit(prob) as an offset, the factors add nothing** (joint LR test p = 0.93; every extra
# coefficient's CI contains 0). This is consistent with clicks being drawn as Bernoulli(prob) on the
# displayed ads. It is a "no evidence against" result, with limited power (380 clicks), and
# conditional on the displayed sample (selection by prob).

# %% [markdown]
# ### 2.1.4 What each factor does to the auction
#
# The online winner is the top bid × prob. feature_2 is shared by all ads in an auction and
# shifts every logit by the same amount. Because prob is logistic and not exponential, that shift
# changes the prob *ratios* a little, so it can flip a close auction, but rarely. feature_1 is per
# ad, so it can change the order. Counterfactual check with the exact formula: remove one part's
# variation, recompute the online winner, and count the auctions that change hands. "Remove" =
# replace the part by its overall mean.


# %%
def winners(p: pd.Series) -> pd.Series:
    """Online winner (bidder_id) per auction for the given probabilities."""
    idx = (j["bid"] * p).groupby(j["auction_id"]).idxmax()
    return j.loc[idx].set_index("auction_id")["bidder_id"]


actual = winners(j["prob"])
cf_rows = []
for name in parts.columns:
    lp = j["logit_prob"] - parts[name] + parts[name].mean()
    cf_rows.append(
        {
            "part removed": name,
            "auctions with a different winner": int((winners(expit(lp)) != actual).sum()),
            "mean prob → counterfactual": f"{j['prob'].mean():.3f} → {expit(lp).mean():.3f}",
        }
    )
pd.DataFrame(cf_rows).set_index("part removed")

# %% [markdown]
# **Finding (auction).** Removing the advertiser-level part of w·feature_1 changes the winner in
# **448 of 1,000** auctions. Removing feature_2 changes 17, and removing feature_1's variation
# within a bidder changes 12. feature_2 moves the **level** of the click probabilities (and so the
# expected revenue) but hardly **who wins**. The advertiser-level quality term decides the ranking.
#
# ### Result 2.1
#
# | | feature_1 | feature_2 |
# |---|---|---|
# | varies by | ad / advertiser (bidder explains 94 %) | auction = impression (100 %), over the day |
# | relation to bid | none | none |
# | effect on prob | weight differs by advertiser (A 0.2, B 0.5, C 0.1) | weight 4 for everyone; odds ×2.3 over its range |
# | confirmed by clicks | not separately (too little variation) | yes (coef 4.5, CI 2.5–6.6) |
# | role in the auction | decides who wins (448 / 1,000 winners change without it) | sets the level of CTR, rarely the winner (17) |
#
# **Interpretation** (from the data alone; there is no documentation):
# - **feature_1 ≈ an ad-quality / relevance signal of the advertiser's ad**, e.g. a quality score
#   or a historical CTR signal. Its effect is advertiser-specific. Only the product w · feature_1
#   is comparable across advertisers, and on that scale B's ads are clearly the most clickable.
# - **feature_2 ≈ a context factor of the impression**: something about the visit or the page at
#   that time of day (e.g. user activity or traffic quality, highest around noon). It raises the
#   chance of a click for any ad shown. Advertisers' bids (per click) don't react to it, so an
#   impression at noon brings more expected clicks, and more expected revenue, than one at night.
#
# Caveat: these are readings of the data. The **exact, round formula** for prob (−10, 4, 0.2 /
# 0.5 / 0.1) strongly suggests that the data are simulated, so the labels "quality" and "context"
# describe the role of each factor, not a measured real-world quantity.

# %% [markdown]
# ## 2.2 Join with the bids; online bid
#
# The join (one row per auction × participating bidder) was built at the top with
# `join_bids_features`, which checks the 1:1 match and the equal times. The online bid is
# bid × prob: the price per click times the chance of a click, i.e. **the expected payment per
# impression if that ad were shown and charged its own bid**. (Already used in 2.1.3 to find the
# displayed ad.)

# %%
j["online_bid"] = j["bid"] * j["prob"]
assert j["online_bid"].notna().all() and (j["online_bid"] > 0).all()
print(f"rows: {len(j)} (= 2,641 bids = 2,641 feature rows, N01 §6)")
print(
    j.groupby("bidder_id")[["bid", "prob", "online_bid"]]
    .agg(["mean", "median"])
    .round(3)
    .to_string()
)
j[["auction_id", "bidder_id", "bid", "prob", "online_bid", "click"]].head(6)

# %% [markdown]
# **Finding.** The three bidders bid alike per click (mean bid 17.7–18.2, N00 §3), but B's ads are
# about 1.7× as likely to be clicked, so B's online bids are much higher. The table above gives the
# exact means.
#
# ## 2.3 Winner by online bid; change against Part 1
#
# Wide tables (one row per auction, a column per bidder) of bids and probs go into
# `run_online_auctions` (tested in `tests/test_auction.py`). Part 1 is recomputed on the same
# auctions with `run_auctions` (1/k ties, as in N02).

# %%
bids_w = j.pivot(index="auction_id", columns="bidder_id", values="bid")[list(BIDDERS)]
probs_w = j.pivot(index="auction_id", columns="bidder_id", values="prob")[list(BIDDERS)]
assert bids_w.equals(bids.set_index("auction_id")[list(BIDDERS)])  # pivot = original wide bids

online = run_online_auctions(bids_w, probs_w)
part1 = run_auctions(bids_w)
win_cols = [f"win_{b}" for b in BIDDERS]

# Checks: no ties in the online score (N01 §6); every click went to our online winner.
assert (online["n_tied"] == 1).all()
online_winner = online[win_cols].idxmax(axis=1).str.removeprefix("win_")
clicked_by = j[j["click"] == 1].set_index("auction_id")["bidder_id"]
assert (online_winner.loc[clicked_by.index] == clicked_by).all()
print(f"clicks on our online winner: {len(clicked_by)} / {len(clicked_by)}")

shares = pd.DataFrame(
    {
        "Part 1: by bid (%)": 100 * part1[win_cols].mean().to_numpy(),
        "Part 2: by bid × prob (%)": 100 * online[win_cols].mean().to_numpy(),
    },
    index=list(BIDDERS),
)
shares["change (pp)"] = shares.iloc[:, 1] - shares.iloc[:, 0]
shares["mean prob"] = j.groupby("bidder_id")["prob"].mean()
shares["auctions taken part in"] = j["bidder_id"].value_counts()
shares

# %% [markdown]
# Who took whose wins? Rows: the Part 1 winner (ties split 1/k), columns: the online winner. The
# off-diagonal cells are auctions that changed hands.

# %%
flow = pd.DataFrame(
    part1[win_cols].to_numpy().T @ online[win_cols].to_numpy(),
    index=[f"Part 1: {b}" for b in BIDDERS],
    columns=[f"online: {b}" for b in BIDDERS],
)
changed = len(online) - np.trace(flow.to_numpy())
print(
    f"auctions with a different winner (ties counted fractionally): {changed:.1f} of {len(online)}"
)

# How much lower a bid can win: the online winner's bid relative to the top bid, where they differ
top_bid = bids_w.max(axis=1)
winner_bid = (bids_w * online[win_cols].to_numpy()).sum(axis=1)
lower = winner_bid < top_bid
print(
    f"online winner bid less than the top bid in {lower.sum()} auctions; "
    f"its bid / top bid there: median {(winner_bid / top_bid)[lower].median():.2f}, "
    f"min {(winner_bid / top_bid)[lower].min():.2f}"
)
flow.round(1)

# %% [markdown]
# **What causes the difference?** The two rankings use the same auctions and the same bids, so
# selective entry (B skips cheap auctions, N00 §2) affects both alike. The only new input is
# `prob`. Section 2.1 split it into an advertiser-level quality term (w · mean feature_1), the
# within-advertiser variation of feature_1, and the context term 4·feature_2. Recompute the online
# shares with each term replaced by its overall mean: the term whose removal brings the shares
# back to Part 1 is the cause.


# %%
def online_shares(p: pd.Series) -> pd.Series:
    """Online win shares (%) for row-level probabilities p (aligned with j)."""
    pw = j.assign(p=p).pivot(index="auction_id", columns="bidder_id", values="p")[list(BIDDERS)]
    res = run_online_auctions(bids_w, pw)
    return 100 * res[win_cols].mean().rename(lambda c: c.removeprefix("win_"))


cause = pd.DataFrame(
    {"Part 1 (bid only)": shares["Part 1: by bid (%)"], "online (actual)": online_shares(j["prob"])}
)
for name in parts.columns:
    cause[f"online, {name} → mean"] = online_shares(
        expit(j["logit_prob"] - parts[name] + parts[name].mean())
    )
cause.T.round(1)

# %% [markdown]
# **Finding (2.2–2.3).**
# - **Win shares by online bid: B 70.3 %, A 15.5 %, C 14.2 %**, against Part 1 (bid only)
#   B 26.2 %, A 35.8 %, C 38.0 %. B gains 44.1 pp, A loses 20.3 pp and C 23.8 pp. Online there are
#   no ties, and the online winner is the clicked ad in all 380 clicked auctions, so this is the
#   allocation that actually happened.
# - **453 of the 1,000 auctions change hands** (Part 1 ties counted fractionally). Almost all go to
#   B: 215 from A, 227 from C. The only other flow is C → A (11.5). B keeps every auction it won by
#   bid. In 411 auctions the online winner bid less than the highest bidder: median 77 % of the
#   top bid, down to 53 %.
# - **Cause: the advertiser-level click quality.** The bids per click are alike, but B's ads are
#   clicked ~1.7× as often (mean prob B 0.43, A 0.26, C 0.25). With only the advertiser-level
#   term w · mean feature_1 equalised, the online shares return to Part 1's (35.2 / 26.7 / 38.1 vs
#   35.8 / 26.2 / 38.0, within 0.6 pp; not decomposed further. One plausible source: Part 1
#   splits ties 1/k, while here the small remaining prob differences break them). Removing
#   feature_2 or the within-advertiser variation of feature_1 leaves the online shares almost
#   unchanged (within 0.5 pp). The order B > A > C on that term (1.00 > 0.20 > 0.15) also
#   explains the direction of the flows (nobody takes wins from B, and A takes a few from C).
# - **Why the platform ranks this way** (background, not a result): the seller is paid per click,
#   so bid × prob is the expected revenue per impression. Ranking by it shows the ad that is
#   expected to pay most, and also the one users are more likely to click. A high bid with a
#   rarely clicked ad doesn't win.

# %% [markdown]
# ## 2.4 Price per click
#
# Rule: price per click = p.p.₂ / p.p.₁ × bid₂, where 1 and 2 are the first and second in the
# **online-bid ranking** (translator note T5). Equivalently, price = score₂ / p.p.₁: the winner
# pays per click just enough that its own score would equal the runner-up's. So:
# - it never exceeds the winner's bid (score₁ ≥ score₂ ⇒ bid₁ ≥ score₂ / p.p.₁);
# - it doesn't depend on the winner's bid, which only decides *whether* it wins (the assignment's
#   remark); this is the second-price idea in score units, so bidding one's true value per click
#   stays a sensible strategy (background);
# - a better ad (higher p.p.₁) pays **less** per click for the same runner-up.
#
# Edge cases (R14): a single bidder has no runner-up, so the price is 0 per click (as R4 in
# Part 1). There are no ties in the online score (checked in 2.3). `run_online_auctions` already
# computed the price; here it is checked and summarised.

# %%
online["winner"] = online_winner
online["winner_bid"] = winner_bid
online["click"] = j.groupby("auction_id")["click"].sum()
single = online["n_bidders"] == 1
multi = ~single

# Checks: the rule written out on the long table equals the function's output
w_rows = j.set_index("auction_id").loc[online.index]
w_rows = w_rows[w_rows["bidder_id"] == online.loc[w_rows.index, "winner"]]
assert (w_rows.index == online.index).all()
assert np.allclose(
    online.loc[multi, "price"], online.loc[multi, "second_score"] / w_rows.loc[multi, "prob"]
)
assert (online.loc[single, "price"] == 0).all()
assert (online["price"] <= online["winner_bid"] + 1e-9).all()

ratio = (online["price"] / online["winner_bid"])[multi]
print(f"single-bidder auctions (price 0): {single.sum()}")
print(
    "price per click, ≥ 2 bidders: "
    + ", ".join(
        f"{k} {v:.2f}"
        for k, v in online.loc[multi, "price"].describe()[["mean", "50%", "min", "max"]].items()
    )
)
print(f"price / winner's bid, ≥ 2 bidders: mean {ratio.mean():.3f}, median {ratio.median():.3f}")
print(
    "per winner: "
    + online[multi]
    .groupby("winner")
    .agg(n=("price", "size"), mean_price=("price", "mean"), mean_bid=("winner_bid", "mean"))
    .round(2)
    .to_string()
)
online.loc[
    [100, 101, 102], ["winner", "winner_bid", "winner_prob", "second_score", "price", "click"]
]

# %% [markdown]
# **Finding (2.4).** In the 958 auctions with ≥ 2 bidders the price per click has median 9.63
# (mean 13.06, range 1.24–111.97); 42 single-bidder auctions pay 0. The winner pays on average
# **69 % of its bid** per click (Part 1: 78.6 % of the bid, N02 §1.2). The quality discount is
# visible per winner: with similar bids (mean 18.9–21.2), B pays 11.79 per click, A 15.58 and
# C 17.26, because a higher p.p.₁ divides the runner-up's score. Example: auction 100, B wins
# with bid 32 and p.p. 0.316 against C's score 3.009, so B pays 3.009 / 0.316 = 9.51 per click
# (in Part 1, B also won this auction by bid and paid the second bid, 18). All checks pass: the
# rule written out equals the function, and price ≤ the winner's bid everywhere.
#
# ## 2.5 Total revenue
#
# The winner pays only if its ad was clicked, so the **realized revenue** is Σ price × click over
# all auctions (R15, main answer). The observed clicks can be used because our online winner is the
# ad that was actually displayed (2.3: 380 / 380 clicks).
#
# Check: the **expected revenue** under `prob` is Σ price × p.p.₁ = Σ score₂ (the runner-up's online
# bid). If clicks are Bernoulli(prob) (2.1.3, and prob calibrated, N01 §6), the realized revenue
# should differ from the expected by no more than chance: its standard deviation is
# √Σ price² · p(1 − p).

# %%
realized = (online["price"] * online["click"]).sum()
expected = online["expected_revenue"].sum()
sd = np.sqrt((online["price"] ** 2 * online["winner_prob"] * (1 - online["winner_prob"])).sum())
print(
    f"realized revenue  Σ price × click = {realized:,.2f}  (from {int(online['click'].sum())} clicks)"
)
print(f"expected revenue  Σ price × prob  = {expected:,.2f}  (± {sd:.1f} sd of the realized sum)")
print(f"realized − expected = {realized - expected:+.1f} = {(realized - expected) / sd:+.2f} sd")
print(f"clicked single-bidder auctions (paid 0): {int(online.loc[single, 'click'].sum())}")

by_winner = online.groupby("winner").agg(
    auctions_won=("price", "size"),
    clicks=("click", "sum"),
    realized=("price", lambda s: (s * online.loc[s.index, "click"]).sum()),
    expected=("expected_revenue", "sum"),
)
by_winner["share of realized (%)"] = 100 * by_winner["realized"] / realized
by_winner.round(1)

# %% [markdown]
# **Units (R13).** Part 1's revenue (16,165, N02 §1.3) charged the price in **every** auction;
# Part 2 charges **per click**, and only 380 of the 1,000 auctions had one. The two totals are not
# comparable. A like-for-like comparison is the expected revenue if Part 1's bid-only ranking were
# used with per-click charging (the Part 1 winner pays the second bid per click, with its own
# prob as the click chance; ties split 1/k). This is a what-if: it assumes that a Part 1 winner
# would be clicked with its `prob`, which is calibrated only on the ads actually displayed.

# %%
p1_shares = part1[win_cols].to_numpy()
p1_winner_prob = np.nansum(p1_shares * probs_w.to_numpy(), axis=1)
p1_expected = (part1["price"].to_numpy() * p1_winner_prob).sum()
print(f"expected revenue, bid ranking, pay second bid per click: {p1_expected:,.2f}")
print(
    f"expected revenue, online ranking (Part 2):               {expected:,.2f}  ({100 * (expected / p1_expected - 1):+.1f} %)"
)
print(
    f"expected clicks: bid ranking {p1_winner_prob.sum():.1f}, online ranking {online['winner_prob'].sum():.1f}"
)

# %% [markdown]
# **Finding (2.5).**
# - **Total revenue (realized): 4,548.17**, from 380 clicks; single-bidder auctions contribute 0
#   (13 of them were clicked for free). B, the winner of 703 auctions, brings 78.6 % of it.
# - Check: the expected revenue under prob is 4,643.44. The difference, −95.3, is −0.38 sd of the
#   realized sum (sd 248.5), i.e. well within chance. This agrees with prob being calibrated.
# - Part 1's 16,165 is **not comparable** (charged per auction, not per click). Like for like, i.e.
#   per-click charging, expected under prob: the bid-only ranking would earn **4,881.98**, so the
#   online ranking earns **4.9 % less**, but brings **27 % more expected clicks** (377.7 vs 298.2).
#   Reason: the online winner is usually B, whose higher p.p. lowers its price per click
#   (score₂ / p.p.₁). Quality ranking here buys clicks (user experience, advertiser value) at the
#   cost of short-term revenue. This rests on prob being right for ads that were not displayed,
#   which can't be checked from clicks; prob is an exact formula (2.1.2) and calibrated on the
#   displayed ads (N01 §6).
#
# ### What-if: monetising single-bidder auctions with a reserve (seller's view)
#
# With price 0, a single bidder gets its clicks for free. A seller (e.g. Seznam) would set a
# **reserve on the online bid**: an ad is shown only if bid × prob ≥ r, and the winner pays
# max(score₂, r) / p.p.₁ per click (option (b) in R14). Because the floor is on the score, a
# rarely clicked ad needs a higher bid to clear it, the same logic as the ranking. It never
# changes *which* ad wins (only the price, or the slot stays unsold), so the realized revenue can
# still be computed from the observed clicks. Assumptions: bids don't react to r; an unsold slot is
# worth 0 to the seller; r is chosen on the same data, so the best r is optimistic. Clicks are
# few, so the realized curve is noisy; the expected curve is the steadier guide.

# %%
r_grid = np.round(np.arange(0, 8.01, 0.1), 2)
curve = []
for r in r_grid:
    o = run_online_auctions(bids_w, probs_w, reserve=float(r))
    rev = o["price"] * online["click"]
    curve.append(
        {
            "r": r,
            "realized": rev.sum(),
            "expected": o["expected_revenue"].sum(),
            "expected: single bidder": o.loc[single, "expected_revenue"].sum(),
            "expected: ≥ 2 bidders": o.loc[multi, "expected_revenue"].sum(),
            "realized: single bidder": rev[single].sum(),
            "unsold": int((~o["sold"]).sum()),
        }
    )
curve = pd.DataFrame(curve).set_index("r")
r_best_e, r_best_r = curve["expected"].idxmax(), curve["realized"].idxmax()
ceiling_real = (online["winner_bid"] * online["click"])[single].sum()
ceiling_exp = online.loc[single, "top_score"].sum()
print(
    f"ceiling from single-bidder auctions (charge the full bid per click): realized {ceiling_real:.1f}, "
    f"expected {ceiling_exp:.1f}"
)
print(
    f"top score (bid × prob) in single-bidder auctions: median {online.loc[single, 'top_score'].median():.2f}, "
    f"all auctions: median {online['top_score'].median():.2f}"
)
for label, r in [("r = 0", 0.0), ("best expected", r_best_e), ("best realized", r_best_r)]:
    row = curve.loc[r]
    print(
        f"{label:14s} r = {r:.1f}: expected {row['expected']:,.1f} ({100 * (row['expected'] / curve.loc[0.0, 'expected'] - 1):+.2f} %), "
        f"realized {row['realized']:,.1f} ({100 * (row['realized'] / curve.loc[0.0, 'realized'] - 1):+.2f} %), unsold {int(row['unsold'])}"
    )
d = curve.loc[r_best_e] - curve.loc[0.0]
print(
    f"gain at best expected r: single-bidder {d['expected: single bidder']:+.1f}, ≥ 2 bidders {d['expected: ≥ 2 bidders']:+.1f}"
)
below = curve.index[(curve.index > r_best_e) & (curve["expected"] < curve.loc[0.0, "expected"])]
print(
    f"expected revenue falls below the r = 0 level from r = {below.min() if len(below) else 'n/a (not in grid)'}"
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve.index, curve["expected"], color="#257de0", label="expected (Σ price × prob)")
ax.plot(curve.index, curve["realized"], color="#e0711f", label="realized (Σ price × click)")
ax.axhline(curve.loc[0.0, "expected"], color="#257de0", lw=0.8, ls=":")
ax.axhline(curve.loc[0.0, "realized"], color="#e0711f", lw=0.8, ls=":")
ax.set(
    xlabel="reserve r on the online bid (bid × prob, currency per impression)",
    ylabel="total revenue (currency)",
    title="Revenue vs reserve on the online bid (train, 1,000 auctions)",
)
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **Finding (what-if).** The money at stake is small: even charging each single bidder its full
# bid per click would add at most 233 realized (5 % of 4,548) or 178 expected (4 % of 4,643).
# - A reserve on the online bid of **r ≈ 1.3** maximises expected revenue in-sample: 4,683.2,
#   **+0.86 %** (realized +1.16 %). The gain comes from single-bidder auctions (+50.7 expected);
#   auctions with ≥ 2 bidders lose a little (−10.9), because 37 slots in total stay unsold.
# - The realized curve peaks at r = 1.7 (+1.64 %) but is noisy (380 clicks). Above r ≈ 2.3 the
#   expected revenue falls below the r = 0 level, and it drops steeply from r ≈ 3, where many
#   ordinary auctions (median top score 5.29) start to go unsold.
# - The same picture as Part 1.3: a low floor is a modest, mostly single-bidder gain. The choice
#   of r should be made out of sample (e.g. on the test period or by cross-validation), and with
#   the cost of unsold slots and fewer clicks in mind.
