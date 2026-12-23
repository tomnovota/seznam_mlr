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
hour = auc["time"].dt.hour + auc["time"].dt.minute / 60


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
