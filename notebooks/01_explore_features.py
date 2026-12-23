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
# # 01 — Features: exploration, cleaning and preparation
#
# Files: `features_train.csv` (with `prob`) and `features_test.csv` (without `prob`). One row per
# auction × participating bidder: `feature_1`, `feature_2`, the model-estimated click probability
# `prob` (train only) and the observed `click`.
#
# **Structure of this notebook**
# 1. Integrity: keys, rows per auction, time
# 2. `feature_2`
# 3. `feature_1`
# 4. `prob` and how it relates to the features
# 5. `click`
# 6. Join with the bids; who gets the clicks
# 7. Train vs test: the scale of the test features
# 8. Cleaning and preparation → `data/processed/`
#
# This is exploration only. The interpretation of the factors is Part 2.1; the click model is
# Part 3. Decisions are recorded in `docs/data_exploration_cleaning.md` and `docs/review_log.md`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from seznam_mlr.data import BIDDERS, bids_to_long, join_bids_features, load_bids, load_features
from seznam_mlr.paths import DATA_PROCESSED

pd.set_option("display.width", 120)
pd.set_option("display.precision", 4)
plt.rcParams["figure.figsize"] = (10, 3.5)

# load_features already checks: unique (auction_id, bidder_id), known bidders, no missing values,
# click in {0, 1}, prob in [0, 1]
feats = {s: load_features(s) for s in ("train", "test")}
for s, df in feats.items():
    print(f"{s}: {df.shape}, columns {list(df.columns)}")
ft, fte = feats["train"], feats["test"]
ft.head(3)

# %% [markdown]
# ## 1. Integrity

# %%
for s, df in feats.items():
    g = df.groupby("auction_id")
    print(f"--- {s}")
    print(
        "auctions:",
        df["auction_id"].nunique(),
        "| rows per auction:",
        g.size().value_counts().sort_index().to_dict(),
    )
    print("one time per auction:", bool((g["time"].nunique() == 1).all()))
    print("rows per bidder:", df["bidder_id"].value_counts().sort_index().to_dict())
    print(df.describe().T[["mean", "std", "min", "max"]])

# %% [markdown]
# **Finding.** Keys are unique, each auction has one time, and the rows per auction match the bids
# file's participation counts (notebook 00). The features file therefore has a row exactly for each
# submitted bid (verified by the join in section 6). The test features are an order of magnitude
# larger than train (section 7).

# %% [markdown]
# ## 2. `feature_2`
#
# Is it a property of the auction (identical for all bidders in it) or of the bidder?

# %%
for s, df in feats.items():
    spread = df.groupby("auction_id")["feature_2"].agg(lambda x: x.max() - x.min())
    print(f"{s}: max within-auction range of feature_2 = {spread.max():.3g}")

# %%
auc = ft.groupby("auction_id").agg(time=("time", "first"), feature_2=("feature_2", "first"))
hours = auc["time"].dt.hour + auc["time"].dt.minute / 60
fig, ax = plt.subplots()
ax.plot(hours, auc["feature_2"], lw=0.8)
ax.set(
    xlabel="hour of day (train)",
    ylabel="feature_2",
    title="feature_2 over the day (one value per auction)",
)
plt.show()
lag1 = auc["feature_2"].autocorr(lag=1)
print(f"lag-1 autocorrelation of feature_2 between consecutive auctions: {lag1:.3f}")
print("hourly mean:", auc.groupby(auc["time"].dt.hour)["feature_2"].mean().round(3).to_dict())

# %% [markdown]
# How much of feature_2 does a smooth daily curve explain? (A polynomial in the hour of day,
# descriptive only.)

# %%
for deg in (2, 4):
    X = np.vander(hours, deg + 1)
    fit = sm.OLS(auc["feature_2"].values, X).fit()
    print(
        f"polynomial degree {deg} in hour: R² = {fit.rsquared:.3f}, residual std = {np.sqrt(fit.scale):.4f}"
    )

# %% [markdown]
# **Finding.** `feature_2` is **exactly constant within an auction** (range 0), so it describes the
# auction context, not the ad. It follows a smooth **daily curve**: it rises from about 2.10 at 02h to
# about 2.25 around noon and falls to about 2.02 at 23h. A quadratic in the hour explains R² = 0.979,
# and consecutive auctions have autocorrelation 0.979. A working hypothesis for Part 2.1: a
# time-of-day / traffic or user-activity factor. Not yet confirmed.

# %% [markdown]
# ## 3. `feature_1`

# %%
desc = ft.groupby("bidder_id")["feature_1"].describe()
desc

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for b in BIDDERS:
    x = ft[ft.bidder_id == b]
    axes[0].hist(x["feature_1"], bins=30, histtype="step", lw=1.5, label=b)
    axes[1].scatter(
        x["time"].dt.hour + x["time"].dt.minute / 60, x["feature_1"], s=4, alpha=0.5, label=b
    )
axes[0].set(xlabel="feature_1", ylabel="number of rows", title="feature_1 by bidder (train)")
axes[1].set(xlabel="hour of day (train)", ylabel="feature_1", title="feature_1 over the day")
for a in axes:
    a.legend(title="bidder")
plt.tight_layout()
plt.show()

# %%
rows = []
for b in BIDDERS:
    x = ft[ft.bidder_id == b]
    rows.append(
        {
            "bidder": b,
            "Spearman(feature_1, time)": stats.spearmanr(x["auction_id"], x["feature_1"]).statistic,
            "Spearman(feature_1, feature_2)": stats.spearmanr(
                x["feature_2"], x["feature_1"]
            ).statistic,
            "lag-1 autocorr": x["feature_1"].autocorr(lag=1),
            "Shapiro p": stats.shapiro(x["feature_1"]).pvalue,
        }
    )
pd.DataFrame(rows)

# %% [markdown]
# Share of feature_1 variance explained by the bidder identity:

# %%
between = ft.groupby("bidder_id")["feature_1"].transform("mean")
r2 = (
    1
    - ((ft["feature_1"] - between) ** 2).sum()
    / ((ft["feature_1"] - ft["feature_1"].mean()) ** 2).sum()
)
print(f"R² of feature_1 ~ bidder: {r2:.3f}")

# %% [markdown]
# **Finding.** `feature_1` is a **per-bidder level plus noise**: means 1.00 (A), 2.00 (B), 1.50 (C),
# each with std ≈ 0.10, Gaussian-looking (Shapiro p ≥ 0.12). The bidder explains R² = 0.943 of its
# variance. It shows no trend over the day, no relation to feature_2, and no autocorrelation
# (|ρ| < 0.05). A working hypothesis for Part 2.1: an ad-specific quality or relevance score.

# %% [markdown]
# Does feature_1 relate to the bid? (Within bidder, using the bids file.)

# %%
jt = join_bids_features(bids_to_long(load_bids("train")), ft)
for b in BIDDERS:
    x = jt[jt.bidder_id == b]
    r = stats.spearmanr(x["feature_1"], x["bid"])
    print(f"{b}: Spearman(feature_1, bid) = {r.statistic:.3f}, p = {r.pvalue:.3f}")

# %% [markdown]
# **Finding.** feature_1 is unrelated to the bid (|ρ| ≤ 0.043, p ≥ 0.2). The ad's click-relevant
# factor and the advertiser's bid look independent.

# %% [markdown]
# ## 4. `prob` and how it relates to the features

# %%
print(ft.groupby("bidder_id")["prob"].describe())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for b in BIDDERS:
    x = ft[ft.bidder_id == b]
    axes[0].scatter(x["feature_1"], x["prob"], s=4, alpha=0.5, label=b)
    axes[1].scatter(x["feature_2"], x["prob"], s=4, alpha=0.5, label=b)
axes[0].set(xlabel="feature_1", ylabel="prob", title="prob vs feature_1 (train)")
axes[1].set(xlabel="feature_2", ylabel="prob", title="prob vs feature_2 (train)")
for a in axes:
    a.legend(title="bidder")
plt.tight_layout()
plt.show()

# %% [markdown]
# Is `prob` a (near-)deterministic function of the two features? Fit logit(prob) on the features
# with OLS. A very high R² would mean the "other model" uses only these two factors, which matters
# for Part 3 (what our model can hope to achieve). Descriptive only, not the Part 3 model.

# %%
logit_p = np.log(ft["prob"] / (1 - ft["prob"]))
specs = {
    "f1 + f2": ft[["feature_1", "feature_2"]],
    "f1 + f2 + bidder": pd.concat(
        [
            ft[["feature_1", "feature_2"]],
            pd.get_dummies(ft["bidder_id"], drop_first=True, dtype=float),
        ],
        axis=1,
    ),
}
for name, X in specs.items():
    fit = sm.OLS(logit_p, sm.add_constant(X)).fit()
    print(f"logit(prob) ~ {name}: R² = {fit.rsquared:.4f}, residual std = {np.sqrt(fit.scale):.4f}")
    print("   coefs:", fit.params.round(3).to_dict())
for b in BIDDERS:  # does the CTR model use the bid? (it shouldn't)
    print(
        f"{b}: Spearman(prob, bid) = {stats.spearmanr(jt.loc[jt.bidder_id == b, 'prob'], jt.loc[jt.bidder_id == b, 'bid']).statistic:.3f}"
    )

# %% [markdown]
# **Finding.** `prob` is almost a **deterministic logistic function** of the features and the bidder:
# logit(prob) on feature_1, feature_2 and bidder dummies gives R² = 0.9987 (residual std 0.017 on
# the logit scale). Without the bidder dummies, R² is 0.782. The bidder adds an effect beyond
# feature_1 (B +0.53, C −0.19 vs A), and within-bidder feature_1 then matters less (coefficient
# 0.27 vs 0.76). feature_2 enters with ≈ 4.0 in both. prob does not depend on the bid (|ρ| ≤ 0.02).
# **Update (Part 2.1, N03 §2.1.2):** with a separate feature_1 slope per bidder the fit is exact:
# prob = σ(−10 + 4·feature_2 + w·feature_1), w = A 0.2, B 0.5, C 0.1. The "bidder effect" above is
# that per-bidder weight seen through a common-slope model.
# # For Part 3 this means that `click` was very likely generated from these same inputs, so a
# logistic model on feature_1, feature_2 and bidder is a natural baseline. This is a hint, not a
# conclusion.

# %% [markdown]
# ## 5. `click`

# %%
for s, df in feats.items():
    per_auc = df.groupby("auction_id")["click"].sum()
    print(
        f"{s}: click rate per row {df['click'].mean():.4f}, clicks per auction {per_auc.value_counts().sort_index().to_dict()}, "
        f"per bidder {df.groupby('bidder_id')['click'].mean().round(4).to_dict()}"
    )

# %% [markdown]
# At most one click per auction, as the assignment says (only the displayed winner can be
# clicked). The per-row rate mixes "was displayed" with "was clicked given display", so it is not
# a click-through rate. Section 6 separates them.

# %% [markdown]
# ## 6. Join with the bids; who gets the clicks
#
# `join_bids_features` checks a 1:1 match on (auction_id, bidder_id) and the same time in both
# files. Then: is the clicked ad the highest raw bid or the highest online bid (`bid × prob`)?

# %%
joined = {"train": jt, "test": join_bids_features(bids_to_long(load_bids("test")), fte)}
for s, j in joined.items():
    print(
        f"{s}: joined {len(j)} rows = features {len(feats[s])} = long bids {len(bids_to_long(load_bids(s)))}"
    )

j = jt.copy()
j["online_bid"] = j["bid"] * j["prob"]
grp = j.groupby("auction_id")
j["top_bid"] = j["bid"] == grp["bid"].transform("max")
j["top_online"] = j["online_bid"] == grp["online_bid"].transform("max")
clicked = j[j.click == 1]
print(
    f"train clicked rows: {len(clicked)}; top online bid: {clicked.top_online.sum()}, top raw bid: {clicked.top_bid.sum()}"
)
print("auctions tied at the top online bid:", int((grp["top_online"].sum() > 1).sum()))

# %% [markdown]
# Clicks are only observed for the displayed ad, which in train is the top online bid. Taking that
# ad as "displayed", the first look at calibration of `prob`: mean `prob` vs the observed click rate.
# (Selection bias applies: displayed ads were chosen *because* their `bid × prob` was high.)

# %%
shown = j[j.top_online]
calib = shown.groupby("bidder_id").agg(
    n_shown=("click", "size"), mean_prob=("prob", "mean"), click_rate=("click", "mean")
)
calib.loc["all"] = [len(shown), shown["prob"].mean(), shown["click"].mean()]
calib["click_rate 95% CI ±"] = 1.96 * np.sqrt(
    calib.click_rate * (1 - calib.click_rate) / calib.n_shown
)
calib

# %% [markdown]
# **Finding.** The join is exactly 1:1 (2,641 rows in train, 265 in test). **All 380 train clicks
# went to the top online bid**; only 192 of them were also the top raw bid. There are no ties in the
# online bid. So the training data were produced by online (bid × prob) allocation, and click is
# observed only for those displayed ads (selection, review log R3/R8). On the displayed ads,
# **prob looks well calibrated**: mean prob 0.378 vs click rate 0.380 overall, and per bidder
# A 0.255/0.252, B 0.430/0.435, C 0.253/0.247, all within the 95 % CI.

# %% [markdown]
# Test has no `prob`, so the displayed ad can't be reconstructed by the online bid. What is
# observed: which bidder got each click, and whether that was the top raw bid.

# %%
jte = joined["test"]
jte = jte.assign(top_bid=jte["bid"] == jte.groupby("auction_id")["bid"].transform("max"))
ct = jte[jte.click == 1]
print(
    f"test clicked rows: {len(ct)}, by bidder {ct.bidder_id.value_counts().to_dict()}, top raw bid: {ct.top_bid.sum()}"
)

# %% [markdown]
# **Finding.** The test set also has at most one click per auction (28 clicks: 26 B, 2 A). Only 13 of
# the 28 clicks went to the top raw bid, which again points to online allocation. The test click
# rate per row (0.106 vs 0.144 in train) is lower, which fits the lower night-time feature_2.
# Because `click` is present in test, Part 3 can be evaluated on it (review log R2).

# %% [markdown]
# ## 7. Train vs test: the scale of the test features
#
# Test features are on a different scale from train. This section collects the evidence. The
# **decision** (rescale or not) is left to Part 3 (review log R6).

# %%
ratio = pd.DataFrame(
    {
        c: {
            "mean ratio test/train": fte[c].mean() / ft[c].mean(),
            "median ratio test/train": fte[c].median() / ft[c].median(),
            "std ratio test/train": fte[c].std() / ft[c].std(),
        }
        for c in ("feature_1", "feature_2")
    }
)
ratio

# %% [markdown]
# **feature_1** does not change over the day (section 3), so its test distribution can be compared
# with train directly. KS test per bidder, raw and after ÷10:

# %%
rows = []
for b in BIDDERS:
    x_tr = ft.loc[ft.bidder_id == b, "feature_1"]
    x_te = fte.loc[fte.bidder_id == b, "feature_1"]
    rows.append(
        {
            "bidder": b,
            "median ratio": x_te.median() / x_tr.median(),
            "KS p raw": stats.ks_2samp(x_tr, x_te).pvalue,
            "KS D ÷10": stats.ks_2samp(x_tr, x_te / 10).statistic,
            "KS p ÷10": stats.ks_2samp(x_tr, x_te / 10).pvalue,
        }
    )
pd.DataFrame(rows)

# %% [markdown]
# **feature_2** follows the daily curve, and the test covers only the night (00:00–02:10), which
# train doesn't contain. So a KS test is not meaningful. Instead, check that test ÷10 continues the
# train series smoothly: compare the jump at the boundary (last test → first train auction) with
# the usual change between consecutive train auctions.

# %%
auc_te = fte.groupby("auction_id").agg(time=("time", "first"), feature_2=("feature_2", "first"))
steps = auc["feature_2"].diff().dropna()
jump = auc["feature_2"].iloc[0] - auc_te["feature_2"].iloc[-1] / 10
print(
    f"boundary jump (÷10): {jump:.4f}; train step std {steps.std():.4f}; "
    f"share of train steps larger in size: {(steps.abs() > abs(jump)).mean():.3f}"
)
print(f"boundary jump (raw): {auc['feature_2'].iloc[0] - auc_te['feature_2'].iloc[-1]:.2f}")

fig, ax = plt.subplots()
ax.plot(auc["time"], auc["feature_2"], lw=0.8, label="train")
ax.plot(auc_te["time"], auc_te["feature_2"] / 10, lw=0.8, label="test ÷ 10")
ax.set(
    xlabel="time (2022-01-01)",
    ylabel="feature_2",
    title="feature_2: train and test ÷ 10 on one time axis",
)
ax.legend()
plt.show()

# %% [markdown]
# Is the factor exactly 10? The ratio of means (9.37) is misleading for feature_2, because the test
# lies on the low, night-time part of the daily curve. **Timeline reminder:** one day,
# 2022-01-01. Test 00:00–02:09, then train 02:10–23:59. The only point where the two files are
# neighbours in real time is **02:09 → 02:10**.
#
# **Check A, no assumption about a daily cycle (real boundary).** Near 02:10 the curve is locally
# almost linear. Fit a line to feature_2 on one side of the boundary, extrapolate it into the other
# side, and estimate the scale k = argmin Σ(test − k·train_level)². Done in both directions
# (train → test, test → train) and for several window widths.

# %%
t0 = auc["time"].iloc[0]  # first train auction (02:10:56)


def hours_since(t):
    return (t - t0).dt.total_seconds() / 3600


rows = []
for w in (30, 45, 60, 90):
    win = pd.Timedelta(minutes=w)
    a_tr = auc[auc["time"] < t0 + win]
    a_te = auc_te[auc_te["time"] >= t0 - win]
    x_tr, x_te = hours_since(a_tr["time"]), hours_since(a_te["time"])
    # train line extrapolated back to test times -> test_raw ≈ k * level
    line_tr = np.polyfit(x_tr, a_tr["feature_2"], 1)
    lev = np.polyval(line_tr, x_te)
    k_back = (a_te["feature_2"].values @ lev) / (lev @ lev)
    # raw-test line extrapolated forward to train times -> test_level ≈ k * train
    line_te = np.polyfit(x_te, a_te["feature_2"], 1)
    lev_te = np.polyval(line_te, x_tr)
    k_fwd = (lev_te @ a_tr["feature_2"].values) / (a_tr["feature_2"] @ a_tr["feature_2"])
    rows.append(
        {
            "window (min each side)": w,
            "n test": len(a_te),
            "n train": len(a_tr),
            "k (train line → test)": k_back,
            "k (test line → train)": k_fwd,
            "slope train (/h)": line_tr[0],
            "slope test÷10 (/h)": line_te[0] / 10,
        }
    )
pd.DataFrame(rows)

# %% [markdown]
# **Check B, conditional on a daily cycle (the same curve every day).** With one day of data this
# assumption **can't be verified**, so these numbers only support Check A; they don't replace it.
#
# 1. **Periodic fit:** a 24-hour periodic curve (Fourier terms) fitted to train feature_2, predicted
#    at the test times, with the scale k estimated as above.
# 2. **Across midnight:** train ends at 23:59 on Jan 1 and test starts at 00:00 on Jan 1. These are
#    24 hours apart, **not neighbours**. They should be similar only if the day repeats.


# %%
def fourier(h, K):
    cols = {"const": np.ones(len(h))}
    for k in range(1, K + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * h / 24)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * h / 24)
    return pd.DataFrame(cols)


def exact_hour(t):
    return t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600


h_tr, h_te = exact_hour(auc["time"]).values, exact_hour(auc_te["time"]).values
for K in (1, 2, 3):
    fit = sm.OLS(auc["feature_2"].values, fourier(h_tr, K)).fit()
    pred = fit.predict(fourier(h_te, K)).values
    k_hat = (auc_te["feature_2"].values @ pred) / (pred @ pred)
    print(f"Fourier K={K}: train R² = {fit.rsquared:.3f}, estimated scale k = {k_hat:.3f}")
print(
    f"across midnight (24 h apart): mean of the last 10 train auctions (23:47–23:59) = "
    f"{auc['feature_2'].iloc[-10:].mean():.4f}, "
    f"mean of the first 10 test auctions (00:00–00:12) ÷10 = {auc_te['feature_2'].iloc[:10].mean() / 10:.4f}"
)

# %% [markdown]
# **Finding (evidence for R6; decided in Part 3: ÷10, N04 §3.0.2).** Ordered by strength:
# - `feature_1` (no time pattern, so no assumption is needed): test/train median ratio per bidder is
#   10.20 / 10.10 / 9.98 (A/B/C). After ÷10 the test distributions **can't be distinguished** from
#   train (KS p = 0.33 / 0.24 / 0.79); raw, p < 1e-119.
# - `feature_2` at the **real boundary 02:09 → 02:10** (Check A): the estimated k lies between
#   9.98 and 10.06 across all windows (30–90 min) and both directions. The local slopes agree in sign
#   and size (0.035–0.048 /h train vs 0.027–0.041 /h test ÷10). The single-step jump after ÷10 is
#   −0.030, about 2× the typical auction-to-auction step std (0.0136); 2.7 % of train steps are larger.
# - `feature_2` under the **daily-cycle assumption** (Check B, supporting only): the periodic fit
#   gives k = 9.81 / 9.93 / 9.98 for K = 1 / 2 / 3, and the 23:47–23:59 and 00:00–00:12 levels are
#   similar (2.002 vs 2.000 after ÷10).
# - Together: the test features are the train features **× 10**, consistent with a unit or scaling
#   error in the test export (or a deliberate trap). A model applied to the raw test features
#   would extrapolate far outside the training range (train feature_1 max 2.35, test min 7.03).
# - Which side to rescale is a convention: nothing in the data says which scale is "true". Test is
#   mapped to train units because a model in production receives new data converted to its training
#   schema, and train is the larger reference (10× the data, the only split with `prob`).

# %% [markdown]
# ## 8. Cleaning and preparation
#
# **Cleaning.** No row or value is removed or changed: keys are unique, there are no missing
# values, click ∈ {0, 1}, prob ∈ [0, 1], and the join with the bids is exactly 1:1 with matching
# times.
#
# **Preparation.** Save the joined tables (one row per auction × participating bidder, bid +
# features + prob/click) to `data/processed/`. In the test table, the raw features are kept and
# `feature_1_div10`, `feature_2_div10` are **added** next to them. Which version is used is decided in
# Part 3 (review log R6).

# %%
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
out = {
    "train": joined["train"],
    "test": joined["test"].assign(
        feature_1_div10=lambda d: d["feature_1"] / 10, feature_2_div10=lambda d: d["feature_2"] / 10
    ),
}
for s, df in out.items():
    assert not df.duplicated(["auction_id", "bidder_id"]).any()
    path = DATA_PROCESSED / f"joined_{s}.csv"
    df.to_csv(path, index=False)
    print(
        f"saved {path.relative_to(DATA_PROCESSED.parents[1])}: {df.shape}, columns {list(df.columns)}"
    )
