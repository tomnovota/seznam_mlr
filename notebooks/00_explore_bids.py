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
# # 00 — Bids: exploration, cleaning and preparation
#
# Files: `bids_train.csv`, `bids_test.csv`. Each row is one auction; columns `A`, `B`, `C` hold
# the bid of each participant, and an empty cell means the participant did not take part.
#
# **Structure of this notebook**
# 1. Integrity: shapes, keys, time axis
# 2. Participation (missing bids)
# 3. Bid distributions
# 4. Relations between bidders
# 5. Bids over time
# 6. Auction-level facts that Part 1 has to handle (ties, single bidder)
# 7. Train vs test
# 8. Cleaning and preparation → `data/processed/`
#
# This notebook only describes the data. Decisions about the method (tie-breaks, prices in
# single-bidder auctions) are left to the task notebooks and recorded in
# `docs/data_exploration_cleaning.md` and `docs/review_log.md`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from seznam_mlr.data import BIDDERS, bids_to_long, load_bids
from seznam_mlr.paths import DATA_PROCESSED

pd.set_option("display.width", 120)
pd.set_option("display.precision", 3)
plt.rcParams["figure.figsize"] = (10, 3.5)

# load_bids already checks: column names, unique auction_id, bids > 0, no auction without a bid
bids = {s: load_bids(s) for s in ("train", "test")}
for s, df in bids.items():
    print(f"{s}: {df.shape[0]} auctions, columns {list(df.columns)}")
bids["train"].head(3)

# %% [markdown]
# ## 1. Integrity: keys and time axis

# %%
for s, df in bids.items():
    ids = df["auction_id"]
    dt = df["time"].diff().dt.total_seconds().dropna()
    print(
        f"{s}: auction_id {ids.min()}–{ids.max()}, contiguous={ids.tolist() == list(range(ids.min(), ids.max() + 1))}, "
        f"sorted by time={df['time'].is_monotonic_increasing}, "
        f"time {df['time'].min()} – {df['time'].max()}, "
        f"gap between auctions: min {dt.min():.0f} s, max {dt.max():.0f} s, mean {dt.mean():.2f} s"
    )
gap = (bids["train"]["time"].min() - bids["test"]["time"].max()).total_seconds()
print(f"gap between the last test and the first train auction: {gap:.0f} s")

# %% [markdown]
# **Finding.** Both files share one regular time grid: a new auction about every 78.6 s, and
# auction_id follows time. The **test set is the first 100 auctions of the day (ids 0–99) and the
# training set is the next 1,000 (ids 100–1099)**, so the test period comes *before* training.
# For Part 3 this means the test set does not mimic "the future" (review log R1).

# %% [markdown]
# ## 2. Participation (missing bids)

# %%
for s, df in bids.items():
    part = df[list(BIDDERS)].notna()
    pattern = part.apply(lambda r: "".join(b for b in BIDDERS if r[b]), axis=1)
    print(f"--- {s}")
    print("missing bids per bidder:", df[list(BIDDERS)].isna().sum().to_dict())
    print("participation rate:", part.mean().round(3).to_dict())
    print("bidders per auction:", part.sum(axis=1).value_counts().sort_index().to_dict())
    print("participation pattern:", pattern.value_counts().to_dict())

# %% [markdown]
# Is missingness random? If a bidder drops out of the expensive auctions, for example, skipping
# missing bids would bias any "willingness to pay" comparison. Two checks follow: (a) do the
# *other* bidders bid differently when X is missing; (b) does participation change over the day.

# %%
tr = bids["train"]
rows = []
for b in BIDDERS:
    others = [o for o in BIDDERS if o != b]
    other_bids = tr[others].mean(axis=1)  # mean of the other bidders' bids in that auction
    miss = tr[b].isna()
    u = stats.mannwhitneyu(other_bids[miss].dropna(), other_bids[~miss].dropna())
    rows.append(
        {
            "bidder": b,
            "n_missing": int(miss.sum()),
            "others' median bid when missing": other_bids[miss].median(),
            "others' median bid when present": other_bids[~miss].median(),
            "Mann-Whitney p": u.pvalue,
        }
    )
pd.DataFrame(rows)

# %% [markdown]
# The result for B stands out, so it is checked again: B's participation rate by quintile of the
# mean A/C bid (a proxy for how valuable the auction is).

# %%
value_proxy = pd.qcut(tr[["A", "C"]].mean(axis=1), 5)
tr["B"].notna().groupby(value_proxy, observed=True).mean().rename("B participation rate").to_frame()

# %% [markdown]
# **Finding.** A's and C's absences look random. **B's absences are not**: B takes part less often
# in cheap auctions (participation rises from about 0.75 in the lowest quintile to about 0.94 in
# the highest), as if B had a floor or targeting. This matters for Part 1.5 (willingness to pay): B's
# observed bids are a selected sample, so per-bidder averages are not directly comparable.
# Comparing bidders *within the same auction* avoids this.

# %%
hour = tr["time"].dt.hour
part_by_hour = tr[list(BIDDERS)].notna().groupby(hour).mean()
ax = part_by_hour.plot(marker="o")
ax.set(
    xlabel="hour of day (train)",
    ylabel="participation rate",
    title="Participation by hour",
    ylim=(0.5, 1.0),
)
plt.show()
# chi-square test: is participation independent of hour (per bidder)?
for b in BIDDERS:
    ct = pd.crosstab(hour, tr[b].notna())
    print(b, f"chi2 p-value (participation vs hour) = {stats.chi2_contingency(ct).pvalue:.3f}")

# %% [markdown]
# **Finding.** Participation does not depend on the hour of day for any bidder (chi² p ≥ 0.28).

# %% [markdown]
# ## 3. Bid distributions

# %%
long = {s: bids_to_long(df) for s, df in bids.items()}
lt = long["train"]
print("all bids are whole numbers:", {s: bool((l["bid"] % 1 == 0).all()) for s, l in long.items()})
desc = lt.groupby("bidder_id")["bid"].describe()
desc["skew"] = lt.groupby("bidder_id")["bid"].skew()
desc["skew of log(bid)"] = np.log(lt["bid"]).groupby(lt["bidder_id"]).skew()
desc

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
bins = np.arange(0, lt["bid"].max() + 2, 2)
for b in BIDDERS:
    x = lt.loc[lt.bidder_id == b, "bid"]
    axes[0].hist(x, bins=bins, histtype="step", label=b, linewidth=1.5)
    axes[1].hist(np.log(x), bins=30, histtype="step", label=b, linewidth=1.5)
axes[0].set(xlabel="bid (currency units)", ylabel="number of bids", title="Bids (train)")
axes[1].set(xlabel="log(bid)", ylabel="number of bids", title="log(bids) (train)")
for a in axes:
    a.legend(title="bidder")
plt.tight_layout()
plt.show()

# %% [markdown]
# Do the three bidders draw from the same distribution? Pairwise two-sample KS tests on train:

# %%
for i, b1 in enumerate(BIDDERS):
    for b2 in BIDDERS[i + 1 :]:
        ks = stats.ks_2samp(lt.loc[lt.bidder_id == b1, "bid"], lt.loc[lt.bidder_id == b2, "bid"])
        print(f"{b1} vs {b2}: KS D={ks.statistic:.3f}, p={ks.pvalue:.3f}")

# %% [markdown]
# **Finding.** Bids are positive whole numbers with a long right tail (skew ≈ 2.2–2.5), while
# log(bid) is almost symmetric (skew ≈ −0.05–0.0), which points to a roughly **log-normal** shape.
# The three bidders' marginal distributions can't be told apart (KS p ≥ 0.59). Because bids are
# integers, **ties are common** (section 6).

# %% [markdown]
# Outliers: the right tail is long. Are the large bids errors (one bidder, one moment) or a
# natural tail? List the largest bids and check them with Tukey's rule on log(bid).

# %%
logb = np.log(lt["bid"])
q1, q3 = logb.quantile([0.25, 0.75])
hi = lt[logb > q3 + 1.5 * (q3 - q1)]
print(f"bids above the Tukey fence on log scale (> {np.exp(q3 + 1.5 * (q3 - q1)):.1f}): {len(hi)}")
print("by bidder:", hi["bidder_id"].value_counts().to_dict())
lt.nlargest(8, "bid")

# %% [markdown]
# **Finding.** 8 bids lie above the log-scale Tukey fence (≈ 100). They are spread over all three
# bidders and over the day, and in two auctions (471, 711) two bidders bid > 100 together. This
# looks like a natural tail of high-value auctions, not errors, so **no outliers are removed**.

# %% [markdown]
# ## 4. Relations between bidders
#
# If the bids in one auction move together, there is a common auction-level factor (the
# value of the ad slot / the visitor), which matters for interpreting prices and willingness to pay.

# %%
print("Spearman correlation of bids within an auction (train, pairwise complete):")
tr[list(BIDDERS)].corr(method="spearman")

# %% [markdown]
# **Finding.** Bids in the same auction are strongly correlated (Spearman 0.85–0.89). Most of the
# variation in bids comes from the **auction** (a common value of the slot or visitor), not from
# the bidder. This makes prices (second bids) closely track the auction's value, and it is why
# comparing bidders is best done within an auction.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for a, (b1, b2) in zip(axes, [("A", "B"), ("A", "C"), ("B", "C")]):
    a.scatter(tr[b1], tr[b2], s=6, alpha=0.4)
    a.set(
        xscale="log", yscale="log", xlabel=f"bid {b1} (log scale)", ylabel=f"bid {b2} (log scale)"
    )
plt.suptitle("Bids of two bidders in the same auction (train)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Bids over time

# %%
med_by_hour = lt.groupby([lt["time"].dt.hour, "bidder_id"])["bid"].median().unstack()
ax = med_by_hour.plot(marker="o")
ax.set(
    xlabel="hour of day (train)", ylabel="median bid (currency units)", title="Median bid by hour"
)
plt.show()
for b in BIDDERS:
    x = lt[lt.bidder_id == b]
    r = stats.spearmanr(x["auction_id"], x["bid"])
    print(f"{b}: Spearman(bid, time) = {r.statistic:.3f}, p = {r.pvalue:.3f}")

# %% [markdown]
# **Finding.** There is no clear trend over the day. Spearman correlation with time is ≤ 0.075 for
# every bidder; only B reaches p = 0.03, which is weak given three tests and the effect size.

# %% [markdown]
# ## 6. Auction-level facts that Part 1 has to handle
#
# Only counted here. *How* to handle them is decided in Part 1 (review log R4, R7).

# %%
for s, df in bids.items():
    b = df[list(BIDDERS)]
    n_part = b.notna().sum(axis=1)
    n_top = b.eq(b.max(axis=1), axis=0).sum(axis=1)  # NaN never equals max, so NaN is ignored
    print(f"--- {s}")
    print("single-bidder auctions:", int((n_part == 1).sum()))
    print(
        "auctions with a tie at the top bid:",
        int((n_top > 1).sum()),
        "| by size of tie:",
        n_top[n_top > 1].value_counts().sort_index().to_dict(),
    )
    tied = df[n_top > 1]
    winners_tied = tied[list(BIDDERS)].eq(tied[list(BIDDERS)].max(axis=1), axis=0)
    print("bidders involved in top ties:", winners_tied.sum().to_dict())
    print(
        "top-tie rate among auctions with ≥2 bidders:",
        round((n_top > 1).sum() / (n_part >= 2).sum(), 3),
    )

# %% [markdown]
# **Finding.** Train has **42 single-bidder auctions** (no second bid, so the second price is
# undefined) and **108 auctions tied at the top bid** (97 two-way, 11 three-way): 11 % of the
# auctions with ≥ 2 bidders. The assignment defines neither case, and both have to be decided in
# Part 1 (review log R4, R7).

# %% [markdown]
# ## 7. Train vs test

# %%
rows = []
for b in BIDDERS:
    x_tr = long["train"].query("bidder_id == @b")["bid"]
    x_te = long["test"].query("bidder_id == @b")["bid"]
    ks = stats.ks_2samp(x_tr, x_te)
    rows.append(
        {
            "bidder": b,
            "median train": x_tr.median(),
            "median test": x_te.median(),
            "participation train": bids["train"][b].notna().mean(),
            "participation test": bids["test"][b].notna().mean(),
            "KS D": ks.statistic,
            "KS p": ks.pvalue,
        }
    )
pd.DataFrame(rows)

# %% [markdown]
# Train covers 02:10–24:00 and test 00:00–02:10, so differences could also come from time of day.
# Compare test with the first train hours (02:10–04:10) as well:

# %%
early = long["train"][long["train"]["time"] < long["train"]["time"].min() + pd.Timedelta(hours=2)]
for b in BIDDERS:
    ks = stats.ks_2samp(
        early.query("bidder_id == @b")["bid"], long["test"].query("bidder_id == @b")["bid"]
    )
    print(f"{b}: test vs first 2 h of train: KS D={ks.statistic:.3f}, p={ks.pvalue:.3f}")

# %% [markdown]
# **Finding.** The test bids look like the training bids: same participation rates, and per-bidder
# KS p ≥ 0.23 against the whole train set and ≥ 0.29 against its first two hours. Unlike the
# features (notebook 01), the **bids file shows no shift between train and test**.

# %% [markdown]
# ## 8. Cleaning and preparation
#
# **Cleaning.** No row or value is removed or changed: the checks above found no duplicates, no
# invalid (≤ 0) bids, no auction without a bid, and a regular time axis. Large bids look like a
# natural right tail (spread over all three bidders and over the day), not errors, so they stay.
#
# **Preparation.** For the later tasks, bids are reshaped to long form (one row per auction ×
# participating bidder, missing bids dropped) with `seznam_mlr.data.bids_to_long`, and saved to
# `data/processed/` (git-ignored). The wide form remains available through `load_bids`.

# %%
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
for s, l in long.items():
    path = DATA_PROCESSED / f"bids_{s}_long.csv"
    l.to_csv(path, index=False)
    assert len(l) == bids[s][list(BIDDERS)].notna().sum().sum()
    print(f"saved {path.relative_to(DATA_PROCESSED.parents[1])}: {len(l)} rows")
