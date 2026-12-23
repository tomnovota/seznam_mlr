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
# # 04 — Part 3: click model
#
# Data: `bids_*.csv` joined 1:1 with `features_*.csv` on (auction_id, bidder_id). Train has
# `prob` (the other model's estimate) and `click`; test has `click` but no `prob`.
# Findings reused here are cited as N01 §n (`01_explore_features.py`) and N03 §n
# (`03_part2_online.py`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from seznam_mlr.auction import run_online_auctions
from seznam_mlr.data import BIDDERS, bids_to_long, join_bids_features, load_bids, load_features
from seznam_mlr.model import fit_logistic_l2, predict_logistic
from seznam_mlr.paths import DATA_PROCESSED

pd.set_option("display.width", 120)
pd.set_option("display.precision", 3)

COLORS = {"A": "#257de0", "B": "#e0711f", "C": "#2a9d55"}  # as in N02/N03
W1 = {"A": 0.2, "B": 0.5, "C": 0.1}  # per-bidder weight of feature_1 in prob (N03 §2.1.2)


def formula_prob(df: pd.DataFrame, f1: str = "feature_1", f2: str = "feature_2") -> pd.Series:
    """The other model's prob, recovered exactly on train (N03 §2.1.2)."""
    return expit(-10 + 4 * df[f2] + df["bidder_id"].map(W1) * df[f1])


def online_auctions(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    """Run the online auctions of a long table, ranking by bid × df[prob_col]."""
    wide_b = df.pivot(index="auction_id", columns="bidder_id", values="bid")
    wide_p = df.pivot(index="auction_id", columns="bidder_id", values=prob_col)
    return run_online_auctions(wide_b[list(BIDDERS)], wide_p[list(BIDDERS)])


def win_share(df: pd.DataFrame, res: pd.DataFrame) -> np.ndarray:
    """Each row's share of the win in ``res``: 1 for the sole winner, 1/k under a k-way tie."""
    shares = res[[f"win_{b}" for b in BIDDERS]].set_axis(BIDDERS, axis=1).stack()
    return df.set_index(["auction_id", "bidder_id"]).index.map(shares).to_numpy()


train = join_bids_features(bids_to_long(load_bids("train")), load_features("train"))
test = join_bids_features(bids_to_long(load_bids("test")), load_features("test"))
assert len(train) == 2641 and train["auction_id"].nunique() == 1000
assert test["auction_id"].nunique() == 100 and "prob" not in test
print(f"train rows {len(train)}, test rows {len(test)}")

# %% [markdown]
# ## 3.0 Data for the model
#
# ### 3.0.1 Which rows carry a real label?
#
# `click` can only be 1 for the ad that was displayed. Losers get 0 by construction (Part 2
# text). In train the displayed ad is the top online bid (bid × prob): all clicks sit there
# (N01 §6). Rows of losing ads therefore say nothing about whether they *would* be clicked.

# %%
train["displayed"] = win_share(train, online_auctions(train, "prob"))
assert train["displayed"].isin([0, 1]).all()  # no ties at the top score in train (N01 §6)
train["displayed"] = train["displayed"].astype(int)
assert train.groupby("auction_id")["displayed"].sum().eq(1).all()
assert (train.loc[train["click"] == 1, "displayed"] == 1).all()  # every click on a displayed ad

cover = train.groupby("bidder_id").agg(
    candidate_rows=("bid", "size"),
    displayed_rows=("displayed", "sum"),
    clicks=("click", "sum"),
)
cover["share_of_labelled_rows"] = cover["displayed_rows"] / cover["displayed_rows"].sum()
cover["displayed_rate"] = cover["displayed_rows"] / cover["candidate_rows"]
print(cover.to_string())
print(f"labelled rows: {train['displayed'].sum()}, clicks: {train['click'].sum()}")

# %% [markdown]
# Where in feature space are the labels? For each bidder: prob and feature_1 of the displayed
# ads versus the ads that lost (the ones the model must also score in production).

# %%
where = (
    train.assign(group=np.where(train["displayed"] == 1, "displayed", "lost"))
    .groupby(["bidder_id", "group"])
    .agg(
        n=("prob", "size"),
        prob_median=("prob", "median"),
        prob_min=("prob", "min"),
        prob_max=("prob", "max"),
        f1_median=("feature_1", "median"),
        f1_min=("feature_1", "min"),
        f1_max=("feature_1", "max"),
    )
)
print(where.to_string())

# %% [markdown]
# **Finding 3.0.1.** 1,000 rows carry a real label (380 clicks), and they are mostly B: B 703
# rows / 306 clicks, A 155 / 39, C 142 / 35. B is displayed in 84 % of the auctions it enters,
# A and C in 16–17 %. Within each bidder, though, the displayed and the losing ads cover almost
# the same range of prob and feature_1 (A displayed prob 0.144–0.330, lost 0.135–0.331). The
# selection runs mainly through the **bid**, not through the click features. So the issue is
# *how many* labels A and C have (precision), more than *where* they are (extrapolation).

# %% [markdown]
# ### 3.0.2 Test feature scale, checked with the recovered formula
#
# The test features look ≈ 10× the train scale (N01 §7). Independent check, *conditional on the
# same formula having produced the test data*: compute prob on test from raw and from ÷10
# features, rank each test auction by bid × prob, and see whether the 28 test clicks fall on the
# predicted displayed ad.

# %%
for f in ["feature_1", "feature_2"]:
    test[f"{f}_div10"] = test[f] / 10
test["prob_raw"] = formula_prob(test)
test["prob_div10"] = formula_prob(test, "feature_1_div10", "feature_2_div10")

rows = []
for scale in ["raw", "div10"]:
    col = f"prob_{scale}"
    res = online_auctions(test, col)
    share = win_share(test, res)
    top = share > 0  # the predicted displayed ad, or one of the ads tied for the top
    rows.append(
        {
            "scale": scale,
            "prob median": test[col].median(),
            "prob max": test[col].max(),
            "share prob > 0.99": (test[col] > 0.99).mean(),
            "auctions with a tie at the top": int((res["n_tied"] > 1).sum()),
            "clicks on the (tied) top ad": int(test.loc[top, "click"].sum()),
            "clicks on a sole top ad": int(test.loc[share == 1, "click"].sum()),
            "clicks elsewhere": int(test.loc[~top, "click"].sum()),
            "displayed: expected clicks Σ share × prob": (share * test[col]).sum(),
        }
    )
    test[f"displayed_{scale}"] = share
print(pd.DataFrame(rows).set_index("scale").T.to_string())
n_multi = (test.groupby("auction_id")["click"].sum() > 1).sum()
print(f"test clicks: {test['click'].sum()}, auctions with > 1 click: {n_multi}")
differ = (test["displayed_raw"] != test["displayed_div10"]).groupby(test["auction_id"]).any()
print(f"auctions where raw and ÷10 rank a different ad on top: {differ.sum()}")

# %% [markdown]
# **Finding 3.0.2.** On the raw scale every test prob is 1.0. 16 auctions then tie at the top,
# and 15 of the 28 test clicks fall on ads that could not have been displayed, which is
# impossible. After ÷10, all 28 clicks fall on the top bid × prob ad, with no ties, and the
# expected number of clicks (27.2) matches the 28 observed. The two scales put a different ad
# first in 57 of 100 auctions, so this choice decides Part 3.2. Together with the distribution
# and boundary checks (N01 §7), the test features are taken **÷10**. This check assumes the
# train formula also generated the test data. It confirms the ÷10 scale and the formula at the
# same time; a wrong formula would hardly put all 28 clicks on the top ad.
#
# **Use of the test set (disclosure).** This check uses the test clicks to confirm a
# *preprocessing* step (÷10). The decision already rested on click-free evidence (N01 §7). The
# test set plays no part in choosing, fitting or evaluating-for-production the model
# (3.1.1–3.1.6). It is used again only as a stress test (3.1.7) and, as the assignment requires,
# for the application in Part 3.2.
#
# ### 3.0.3 Decisions for the model (agreed with the user)
#
# - **Rows: the 1,000 displayed ads only.** A loser's `click = 0` is set by the auction, not by
#   a user. Training on all rows would learn P(displayed and clicked), not the P(click | shown)
#   the auction needs. A "won" flag as a feature is circular: the prediction is needed to run
#   the auction. `prob` is used only to find which train ad was displayed, never as a feature.
# - **Is fitting on displayed ads alone biased?** The display choice depended on the bid and on
#   feature_1, feature_2 and the bidder. All of them are observed, and the bid has no role in
#   the click if clicks follow prob. So a model of the right form is not biased by the
#   selection (background: selection on observables). What remains: few labels for A and C,
#   parameters shared across bidders dominated by B, and possible misspecification. Answered
#   by (a) per-bidder terms, (b) a reweighted fit as a check (3.1.5), and (c) checking the
#   error on the *losing* ads (3.1.3). In production, the real remedy is a small share of
#   random display (exploration), so all kinds of ad get labels.
# - **Features.**
#
#   | Candidate | Use | Why |
#   |---|---|---|
#   | feature_2 | candidate | context of the impression (Part 2.1) |
#   | feature_1 | candidate | ad quality (Part 2.1) |
#   | bidder | candidate | 3 fixed advertisers; caveat: no value for a new advertiser |
#   | bid | **no** | set by the advertiser, so a bid-dependent p̂ could be bought; the price rule assumes p does not depend on the bid; and it drove the display selection |
#   | time / hour | **no** | test (00:00–02:09) lies outside the train hours; the daily cycle is in feature_2 |
#   | n. of bidders, others' bids | no | describe the auction, not the visitor |
#   | prob | impossible | not in test |
#
#   Which candidates enter, and in what form, is decided by the data (3.1.2–3.1.3), not copied
#   from the recovered formula.
# - **Test data**: features ÷10 (3.0.2). Test `click` is used for evaluation only.

# %%
d = train[train["displayed"] == 1].sort_values("time").reset_index(drop=True)
test["displayed"] = test["displayed_div10"].astype(int)  # the ÷10 reconstruction, 3.0.2
for f in ["feature_1", "feature_2"]:
    test[f] = test[f"{f}_div10"]  # the model sees test in train units from here on
assert len(d) == 1000 and d["click"].sum() == 380
assert test.groupby("auction_id")["displayed"].sum().eq(1).all()

# %% [markdown]
# ## 3.1 Click model
#
# ### 3.1.1 Candidate models
#
# Logistic regression is the core: its output is a probability, it is well calibrated by
# construction when the form is right, and its coefficients can be read. It is also the
# industry baseline for click prediction (background). Candidates, from simple to complex:
#
# - **M0–M5**: logistic regressions growing from a constant to the form of the recovered formula
#   (a feature_1 slope per bidder).
# - **M6 shrunk slopes**: M5's per-bidder feature_1 slopes, each pulled towards a common slope by
#   an L2 penalty λ (λ → ∞ gives M4, λ → 0 gives M5). The standard remedy when per-group
#   parameters are noisy. λ is tuned by an inner 5-fold CV *inside* each training fold, so the
#   comparison stays nested (no peeking at the held-out fold).
# - **GBM**: gradient-boosted trees on feature_1, feature_2 and bidder. A flexible benchmark: if
#   it does not beat the logistic models, the extra flexibility is not needed. Depth (1–3),
#   learning rate (0.03, 0.1) and leaf size (20, 50) are tuned by an inner 3-fold CV inside each
#   training fold, the number of trees by early stopping, so it gets a fair chance.
#
# M0–M5 are plain maximum likelihood, without a penalty: at most 5 parameters for 380 clicks
# (≥ 76 clicks per parameter). A penalty would only pull probabilities towards the mean and
# hurt the calibration the price depends on. A penalty pays off only where parameters are
# noisy (M5 → M6). Click imbalance (38 % clicks) is mild, so no resampling or class weights:
# both would bias the probabilities. Auctions with a single bidder stay in: their ad was shown,
# so its click is a real label.

# %%
SPECS = {
    "M0 constant": "click ~ 1",
    "M1 bidder": "click ~ C(bidder_id)",
    "M2 f1 + f2 (no bidder)": "click ~ feature_1 + feature_2",
    "M3 bidder + f2": "click ~ C(bidder_id) + feature_2",
    "M4 bidder + f1 + f2": "click ~ C(bidder_id) + feature_1 + feature_2",
    "M5 bidder × f1 + f2": "click ~ C(bidder_id) + C(bidder_id):feature_1 + feature_2",
}


def fit(formula: str, data: pd.DataFrame, weights: np.ndarray | None = None):
    """Binomial GLM with logit link; ``weights`` are frequency-like weights (sensitivity only)."""
    return smf.glm(formula, data, family=sm.families.Binomial(), var_weights=weights).fit()


def glm_learner(formula: str):
    def learn(df: pd.DataFrame):
        m = fit(formula, df)
        return lambda new: m.predict(new).to_numpy()

    return learn


def strata(df: pd.DataFrame) -> pd.Series:
    """Fold strata: bidder × click, so every fold keeps each advertiser's clicks and non-clicks."""
    return df["bidder_id"] + df["click"].astype(str)


def design_m6(df: pd.DataFrame) -> np.ndarray:
    """[1, B, C, f2, f1, f1·A, f1·B, f1·C]; features centred by fixed constants for conditioning
    (the unpenalised intercept and bidder terms absorb the shift, so the model is unchanged)."""
    b = df["bidder_id"].to_numpy()
    f1 = df["feature_1"].to_numpy() - 1.5
    f2 = df["feature_2"].to_numpy() - 2.1
    cols = [np.ones(len(df)), b == "B", b == "C", f2, f1]
    cols += [f1 * (b == k) for k in BIDDERS]
    return np.column_stack(cols).astype(float)


M6_PENALISED = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=float)  # only the per-bidder deviations
M6_LAMBDAS = [0.1, 0.3, 1, 3, 10, 30, 100, 1000]


def learn_m6(df: pd.DataFrame):
    """Fit M6 with λ chosen by an inner stratified 5-fold CV on ``df`` only."""
    X, y = design_m6(df), df["click"].to_numpy()
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    cv_loss = {
        lam: sum(
            row_log_loss(
                y[te], predict_logistic(X[te], fit_logistic_l2(X[tr], y[tr], lam * M6_PENALISED))
            ).sum()
            for tr, te in inner.split(X, strata(df))
        )
        for lam in M6_LAMBDAS
    }
    lam = min(cv_loss, key=cv_loss.get)
    beta = fit_logistic_l2(X, y, lam * M6_PENALISED)
    predict = lambda new: predict_logistic(design_m6(new), beta)
    predict.lam, predict.beta = lam, beta
    return predict


GBM_GRID = [
    {"max_depth": depth, "learning_rate": lr, "min_samples_leaf": leaf}
    for depth in (1, 2, 3)
    for lr in (0.03, 0.1)
    for leaf in (20, 50)
]


def gbm_X(new: pd.DataFrame) -> np.ndarray:
    codes = new["bidder_id"].map({"A": 0, "B": 1, "C": 2})
    return np.column_stack([new["feature_1"], new["feature_2"], codes])


def gbm(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        **params,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=20,
        categorical_features=[2],
        random_state=0,
    )


def learn_gbm(df: pd.DataFrame):
    """GBM with depth, learning rate and leaf size chosen by an inner 3-fold CV on ``df`` only
    (the number of trees by early stopping)."""
    X, y = gbm_X(df), df["click"].to_numpy()
    inner = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, strata(df)))
    cv_loss = [
        sum(
            row_log_loss(y[te], gbm(g).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]).sum()
            for tr, te in inner
        )
        for g in GBM_GRID
    ]
    params = GBM_GRID[int(np.argmin(cv_loss))]
    clf = gbm(params).fit(X, y)
    predict = lambda new: clf.predict_proba(gbm_X(new))[:, 1]
    predict.params = params
    return predict


LEARNERS = {name: glm_learner(f) for name, f in SPECS.items()}
LEARNERS["M6 bidder × f1 + f2, shrunk"] = learn_m6
LEARNERS["GBM f1, f2, bidder"] = learn_gbm
COMPLEXITY = list(LEARNERS)  # the order above = simple → complex


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def scores(y, p) -> dict:
    return {"log_loss": float(row_log_loss(y, p).mean()), "brier": float(np.mean((y - p) ** 2))}


# %% [markdown]
# ### 3.1.2 Cross-validation and the selection rule
#
# Everything here uses the 1,000 displayed train ads only; the test set is not touched.
# Two schemes (one row per auction, so no auction is split across folds):
#
# - **random**: 5-fold stratified by bidder × click, repeated 20× with fixed seeds;
# - **time blocks**: 5 contiguous blocks of the day, each held out once. It checks that the
#   model carries over to another part of the day, as production and the test period need.
#
# **Metrics.**
#
# | Metric | Role | Why |
# |---|---|---|
# | log-loss | **selects** | proper scoring rule; rewards honest probabilities, which the price needs |
# | calibration per advertiser: Σ p̂ vs clicks, z-score | **selects** | the auction compares advertisers, so p̂ must be right for each of them, not only on average |
# | normalised entropy (NE) | reported | log-loss ÷ entropy of the base rate (0.38); < 1 = better than knowing only the average click rate; industry standard |
# | Brier score | reported | squared error on the probability scale |
# | AUC | reported | ranking quality only, blind to calibration |
#
# The reference `prob` is scored on the same rows as a **floor**: if clicks are
# Bernoulli(prob), no model can do much better. It is a yardstick, not a selection input.
#
# **Selection rule (click data only).** (1) mean log-loss within one standard error of the best
# under random CV (paired SE over the 1,000 rows); (2) calibrated for each advertiser, |z| < 2;
# (3) among those, the simplest. A first version of this notebook had only (1) and (3);
# criterion (2) was added after a first run showed that (1) alone is blind to errors between
# advertisers. It is stated here openly (review log R20).


# %%
def cv_folds(scheme: str, data: pd.DataFrame, n_rep: int):
    if scheme == "random":
        for rep in range(n_rep):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            for k, (tr, te) in enumerate(skf.split(data, strata(data))):
                yield rep, k, tr, te
    else:
        blocks = np.array_split(np.arange(len(data)), 5)  # data is sorted by time
        for k, te in enumerate(blocks):
            yield 0, k, np.setdiff1d(np.arange(len(data)), te), te


def oof_predictions(scheme: str, data: pd.DataFrame, n_rep: int = 20) -> dict[str, np.ndarray]:
    """Out-of-fold predictions per model: shape (repeats, rows)."""
    n_rep = n_rep if scheme == "random" else 1
    out = {name: np.full((n_rep, len(data)), np.nan) for name in LEARNERS}
    for rep, _, tr, te in cv_folds(scheme, data, n_rep):
        for name, learn in LEARNERS.items():
            out[name][rep, te] = learn(data.iloc[tr])(data.iloc[te])
    return out


def select(data: pd.DataFrame, oof_random: dict[str, np.ndarray]) -> tuple[pd.DataFrame, str]:
    """The selection rule: (1) one-SE band on log-loss, (2) |z| < 2 per advertiser, (3) simplest."""
    y = data["click"].to_numpy()
    loss = {n: row_log_loss(y, p).mean(axis=0) for n, p in oof_random.items()}
    best = min(loss, key=lambda n: loss[n].mean())
    table = pd.DataFrame(
        {
            n: {
                "Δ log-loss vs best": (loss[n] - loss[best]).mean(),
                "se of Δ": (loss[n] - loss[best]).std(ddof=1) / np.sqrt(len(y)),
            }
            for n in LEARNERS
        }
    ).T
    for b in BIDDERS:
        m = (data["bidder_id"] == b).to_numpy()
        for n, pred in oof_random.items():
            p = pred.mean(axis=0)[m]
            table.loc[n, f"z {b}"] = (y[m].sum() - p.sum()) / np.sqrt((p * (1 - p)).sum())
    table["(1) within 1 SE"] = table["Δ log-loss vs best"] <= table["se of Δ"]
    table["(2) calibrated per advertiser"] = (
        table[[f"z {b}" for b in BIDDERS]].abs().max(axis=1) < 2
    )
    passing = [
        n
        for n in COMPLEXITY
        if table.loc[n, "(1) within 1 SE"] and table.loc[n, "(2) calibrated per advertiser"]
    ]
    return table, passing[0]


y_d = d["click"].to_numpy()
ref_row = row_log_loss(y_d, d["prob"].to_numpy())
H_BASE = float(row_log_loss(y_d, np.full(len(d), y_d.mean())).mean())  # entropy of base rate
oof, cv_rows = {}, []
for scheme in ["random", "time blocks"]:
    oof[scheme] = oof_predictions(scheme, d)
    for name, pred in oof[scheme].items():
        assert not np.isnan(pred).any()
        loss_row = row_log_loss(y_d, pred).mean(axis=0)  # per row, averaged over repeats
        excess = loss_row - ref_row
        cv_rows.append(
            {
                "scheme": scheme,
                "model": name,
                "log_loss": loss_row.mean(),
                "NE": loss_row.mean() / H_BASE,
                "brier": ((y_d - pred) ** 2).mean(),
                "AUC": np.mean([roc_auc_score(y_d, r) for r in pred]),
                "excess vs prob": excess.mean(),
                "excess se": excess.std(ddof=1) / np.sqrt(len(d)),
            }
        )
cv = pd.DataFrame(cv_rows).set_index(["scheme", "model"])
print(
    f"reference prob on the same rows: log-loss {ref_row.mean():.4f}, NE "
    f"{ref_row.mean() / H_BASE:.4f}, brier {((y_d - d['prob']) ** 2).mean():.4f}, "
    f"AUC {roc_auc_score(y_d, d['prob']):.4f}"
)
print(cv.round(4).to_string())

# %% [markdown]
# Selection: (1) the one-SE band, (2) calibration per advertiser, both on random CV.

# %%
sel, CHOSEN = select(d, oof["random"])
p_oof_all = {n: p.mean(axis=0) for n, p in oof["random"].items()}  # OOF, averaged over repeats
print(f"clicks per bidder: {d.groupby('bidder_id')['click'].sum().to_dict()}")
print(sel.round(3).to_string())
print(f"(3) simplest passing both → chosen: {CHOSEN}")

# %% [markdown]
# **Finding 3.1.2.**
#
# - **The floor.** `prob` itself scores log-loss 0.638 (NE 0.960, AUC 0.628) on these rows.
#   Even the exact probabilities beat "the average click rate" by only 4 % in NE, and AUC
#   stays at 0.63: a click is mostly chance. That caps what any model can show on 1,000 clicks.
# - **Every model with feature_2 is within 0.002–0.005 of the floor** under random CV
#   (M3 and M4 0.002, GBM 0.005); by time blocks 0.005–0.008. Time blocks are only slightly
#   worse, so the models carry over between parts of the day. M0 (+0.026) and M1 (+0.011) are
#   clearly worse: feature_2 matters.
# - **Criterion (1)** keeps everything from M2 up; M3 has the best mean log-loss (0.640).
# - **Criterion (2)** removes M2. Without a bidder term it over-predicts C (z = −2.01) and
#   under-predicts A (z = +1.01). This is borderline: |z| = 2.01 against the threshold 2. But
#   it points the same way as the structural argument: M1 ≫ M0 shows the advertisers differ,
#   and M2 can only express that through one common feature_1 slope.
# - **Criterion (3)** then picks **M3 (bidder + feature_2)**, which is also the best on log-loss.
# - **M6 (shrinkage)** is slightly better than M5 on log-loss and much better on the losing ads
#   (3.1.3). Its λ is poorly determined: 0.3 on all data, while a run with folds stratified by
#   click only chose 3. The likelihood is flat in λ, because within one bidder feature_1 varies
#   too little to be worth a slope. M6 still does not beat the simpler M3.
# - **Tuned GBM** picks depth-1 trees, i.e. an additive model with no interactions, close to a
#   logistic model. Its log-loss is close to the logistic ones (0.642), but no better, and its
#   AUC is lower (0.613). The extra flexibility buys nothing here.
# - The AUC of M0 under time blocks (0.43) is an artefact: a constant per block, ranked across
#   blocks. It is not a signal.

# %% [markdown]
# ### 3.1.3 Verification on all candidates (possible only with this dataset)
#
# Not used for the choice. The auction scores *every* candidate, and the winner's price depends
# on the runner-up's probability, but clicks exist only for displayed ads. In a real system the
# true probability is never known; here `prob` is known for all 2,641 train candidates, so each
# model can be checked on the losing ads too. This reads `prob` as the truth (assumption: clicks
# look like Bernoulli(prob), N03 §2.1.3).
#
# Displayed ads get their **out-of-fold** prediction (random CV, averaged over repeats), so the
# comparison is not in-sample; losing ads were never in training and get the full-fit
# prediction. Measures: the probability error, and how many train auctions would pick a
# different winner if the model replaced `prob` in the ranking.

# %%
fits = {name: learn(d) for name, learn in LEARNERS.items()}
print(f"M6 on all 1,000 displayed ads: λ = {fits['M6 bidder × f1 + f2, shrunk'].lam}")
print(f"GBM on all 1,000 displayed ads: {fits['GBM f1, f2, bidder'].params}")
res_prob = online_auctions(train, "prob")
win_cols = [f"win_{b}" for b in BIDDERS]
key = train.set_index(["auction_id", "bidder_id"]).index
d_key = d.set_index(["auction_id", "bidder_id"]).index
rows = []
for name, predict in fits.items():
    p_hat = np.array(predict(train), dtype=float)  # a writable copy
    oof_map = pd.Series(p_oof_all[name], index=d_key)
    shown = train["displayed"].to_numpy() == 1
    p_hat[shown] = oof_map.reindex(key[shown]).to_numpy()
    err = p_hat - train["prob"].to_numpy()
    res = online_auctions(train.assign(p_hat=p_hat), "p_hat")
    changed = res[win_cols].to_numpy().argmax(1) != res_prob[win_cols].to_numpy().argmax(1)
    rows.append(
        {
            "model": name,
            "MAE displayed (OOF)": np.abs(err[shown]).mean(),
            "MAE lost": np.abs(err[~shown]).mean(),
            **{f"MAE {b}": np.abs(err[train["bidder_id"] == b]).mean() for b in BIDDERS},
            "max |err|": np.abs(err).max(),
            "winner differs (of 1,000)": int(changed.sum()),
        }
    )
allc = pd.DataFrame(rows).set_index("model")
print(allc.round(4).to_string())

# %% [markdown]
# **Finding 3.1.3.** The check on all candidates agrees with the click-based choice, and it
# shows what the click data alone could not:
#
# - **M3** has the smallest mean error on every slice (displayed OOF 0.011, lost 0.007; B ties
#   with M6 and M4) and changes the winner in 27 of 1,000 auctions (M6 and M1: 26).
# - **M2 (no bidder)** is close on the displayed ads (most of them B) but off on the losing ads
#   (MAE 0.049, C 0.068), and it would hand **192** auctions to a different winner. It reads C's
#   higher feature_1 as higher quality, which it isn't. The borderline calibration signal in
#   3.1.2 was real.
# - **M5**, the form of the formula, is worse than M3 (MAE lost 0.017, 61 changed winners): 35–39
#   clicks for A and C can't pin down a slope each. **Shrinkage (M6)** cuts that error to 0.008
#   and 26 changed winners, practically level with M3, but with more parameters and a tuned λ.
# - **GBM** is far off (MAE 0.029, 53 changed winners), even though its log-loss on clicks is
#   almost the same (+0.003 vs M3, within one SE). Small log-loss gaps on displayed ads can hide large errors on
#   the candidates the auction ranks.
#
# What M3 leaves out: changes of feature_1 *within* an advertiser. If an advertiser's ad quality
# moves, M3 only sees it after a refit. With more labelled A/C traffic, M6 (or M5) is the
# natural next step.

# %%
assert CHOSEN == "M3 bidder + f2"  # the text below describes this model
model = fit(SPECS[CHOSEN], d)

# %% [markdown]
# ### 3.1.4 The chosen model
#
# Coefficients with 95 % confidence intervals, next to what the recovered formula implies for
# the same terms. The formula's per-ad term w · feature_1 has no column in M3; its average per
# bidder is absorbed by the bidder terms, so those are compared with −10 + mean(w · f1).

# %%
coef = pd.DataFrame(
    {
        "coef": model.params,
        "ci_low": model.conf_int()[0],
        "ci_high": model.conf_int()[1],
        "p": model.pvalues,
    }
)
level = (d["bidder_id"].map(W1) * d["feature_1"]).groupby(d["bidder_id"]).mean()
coef["formula"] = [-10 + level["A"], level["B"] - level["A"], level["C"] - level["A"], 4.0]
print(coef.round(3).to_string())
print(
    f"n = {int(model.nobs)}, clicks = {int(d['click'].sum())}, "
    f"deviance {model.deviance:.1f}, null deviance {model.null_deviance:.1f}"
)
print(f"feature_2 on the displayed ads: {d['feature_2'].min():.3f}–{d['feature_2'].max():.3f}")

# %% [markdown]
# **Model.** logit P(click | displayed) = −10.94 + 4.51 · feature_2 + 0.85 · [B] − 0.07 · [C].
# feature_2 has a slope of 4.51 (95 % CI 2.46–6.56), and a B ad has 2.3× the odds of an A ad
# (e^0.848) in the same context. C does not differ from A (p = 0.80). Each estimate is close to
# what the formula implies (4.0; B +0.80; C −0.05). The intercept's CI is wide because feature_2
# varies little (1.99–2.27 on the displayed ads), so it trades off against the slope; the predictions are much more
# precise than these two numbers alone (3.1.6).

# %% [markdown]
# **Calibration.** Out-of-fold predictions (random CV, averaged over the 20 repeats) grouped
# into deciles: predicted mean vs observed click rate. Also calibration-in-the-large and the
# calibration slope (logistic regression of click on logit of the OOF prediction; ideal 0 and 1).

# %%
p_oof = oof["random"][CHOSEN].mean(axis=0)
cal = (
    pd.DataFrame({"p": p_oof, "click": y_d, "bidder": d["bidder_id"]})
    .assign(decile=lambda x: pd.qcut(x["p"], 10, labels=False))
    .groupby("decile")
    .agg(n=("click", "size"), predicted=("p", "mean"), observed=("click", "mean"))
)
cal["se_observed"] = np.sqrt(cal["predicted"] * (1 - cal["predicted"]) / cal["n"])
print(cal.round(3).to_string())
slope_fit = sm.GLM(y_d, sm.add_constant(logit(p_oof)), family=sm.families.Binomial()).fit()
print(
    f"mean predicted {p_oof.mean():.4f} vs click rate {y_d.mean():.4f}; "
    f"calibration slope {slope_fit.params[1]:.2f} (95 % CI {slope_fit.conf_int()[1][0]:.2f}–"
    f"{slope_fit.conf_int()[1][1]:.2f})"
)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
lim = [0.1, 0.6]
ax[0].plot(lim, lim, color="0.6", lw=1, label="perfect calibration")
ax[0].errorbar(
    cal["predicted"],
    cal["observed"],
    yerr=1.96 * cal["se_observed"],
    fmt="o",
    color="0.2",
    ms=6,
    capsize=3,
    label="decile of OOF prediction (±1.96 se)",
)
ax[0].set(
    xlim=lim,
    ylim=[0, 0.75],
    xlabel="predicted click probability (out-of-fold)",
    ylabel="observed click rate",
    title="Calibration on the 1,000 displayed ads",
)
ax[0].legend(loc="upper left", frameon=False)
p_all = model.predict(train)
for b, mk in zip(BIDDERS, ["o", "s", "^"]):
    sel = train["bidder_id"] == b
    ax[1].scatter(
        train.loc[sel, "prob"],
        p_all[sel],
        s=10,
        marker=mk,
        color=COLORS[b],
        alpha=0.5,
        label=f"bidder {b}",
    )
ax[1].plot([0.1, 0.6], [0.1, 0.6], color="0.6", lw=1)
ax[1].set(
    xlabel="prob (other model / recovered formula)",
    ylabel="our model's prediction",
    title="All 2,641 train candidates (displayed and lost)",
)
ax[1].legend(frameon=False, markerscale=1.5)
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Calibration.** Out of fold, the mean prediction equals the click rate (0.380), and the
# calibration slope is 0.97 (CI 0.69–1.26, ideal 1). The deciles scatter around the diagonal
# within their bands; the largest gap (decile 5: 0.51 observed vs 0.42 predicted) is 1.9 se,
# which is expected for one of ten deciles. Right panel: on all 2,641 candidates, losers
# included, the predictions lie close to `prob` for each bidder.

# %% [markdown]
# ### 3.1.5 Sensitivity: reweighting to the candidate mix
#
# B is 70 % of the labelled rows but 32 % of the candidates. Weighting each displayed row by
# 1 / (its bidder's displayed rate) makes the training mix match the candidate mix. For a model
# of the right form this should change little; a large change would point to misspecification.
# Shown for the chosen model and for M5 (the form of the formula). Weights are normalised to
# mean 1; their standard errors are not used.

# %%
w_bidder = 1 / cover["displayed_rate"]
w = d["bidder_id"].map(w_bidder).to_numpy()
w = w / w.mean()
rows = []
for name in [CHOSEN, "M5 bidder × f1 + f2"]:
    for label, weights in [("unweighted", None), ("weighted", w)]:
        m = fit(SPECS[name], d, weights)
        err = m.predict(train).to_numpy() - train["prob"].to_numpy()
        rows.append(
            {
                "spec": name,
                "fit": label,
                "MAE all candidates": np.abs(err).mean(),
                "MAE lost": np.abs(err[train["displayed"] == 0]).mean(),
                **m.params.round(3).to_dict(),
            }
        )
print(pd.DataFrame(rows).set_index(["spec", "fit"]).T.to_string())

# %% [markdown]
# **Finding 3.1.5.** Reweighting changes little. M3's bidder terms stay the same (B 0.848 →
# 0.851); the feature_2 slope moves from 4.51 to 4.92, well within its CI. The error against
# prob gets slightly *worse* (0.009 → 0.011), as expected when the model is right and weights
# only add variance. Nothing points to misspecification, so the unweighted fit is kept.

# %% [markdown]
# ### 3.1.6 Production error: temporal holdout (train on the past, score the future)
#
# In production the model always predicts *later* traffic than it was trained on. The closest
# imitation inside the data: the first 80 % of the train day (800 displayed ads) is the "past",
# the last 20 % (200 ads) the "future". The **whole pipeline** (cross-validation, inner tuning of
# M6/GBM, the selection rule) is rerun on the past alone; the chosen model is then scored once
# on the future. It is the most production-like test the data allow. It is noisy (200 ads) and
# covers only one stretch of the evening, so CV and the bootstrap (3.1.7) complement it.
#
# The test file is *not* used for this: it lies before train, covers only night hours and needs
# two reconstructions to be scored (R22). It appears in 3.1.7 as a stress test.

# %%
N_PAST = 800
past, future = d.iloc[:N_PAST], d.iloc[N_PAST:]
assert past["time"].max() < future["time"].min()
for name, part in [("past", past), ("future", future)]:
    print(
        f"{name}: {part['time'].min():%H:%M}–{part['time'].max():%H:%M}, {len(part)} ads, "
        f"{part['click'].sum()} clicks {part.groupby('bidder_id')['click'].sum().to_dict()}, "
        f"feature_2 {part['feature_2'].min():.3f}–{part['feature_2'].max():.3f}"
    )

oof_past = oof_predictions("random", past, n_rep=10)
sel_past, chosen_past = select(past, oof_past)
print(sel_past.round(3).to_string())
print(f"chosen on the past alone: {chosen_past}")

# %%
y_f = future["click"].to_numpy()
ref_f = row_log_loss(y_f, future["prob"].to_numpy())
h_f = row_log_loss(y_f, np.full(len(y_f), past["click"].mean())).mean()  # past base rate
future_auctions = train[train["auction_id"].isin(future["auction_id"])]
rows = []
for name, learn in LEARNERS.items():
    predict = learn(past)
    p = predict(future)
    loss_f = row_log_loss(y_f, p)
    err = predict(future_auctions) - future_auctions["prob"].to_numpy()
    rows.append(
        {
            "model": name + ("  ← chosen" if name == chosen_past else ""),
            "log_loss": loss_f.mean(),
            "NE": loss_f.mean() / h_f,
            "brier": np.mean((y_f - p) ** 2),
            "AUC": roc_auc_score(y_f, p),
            "excess vs prob": (loss_f - ref_f).mean(),
            "excess se": (loss_f - ref_f).std(ddof=1) / np.sqrt(len(y_f)),
            "Σ p̂ / clicks": p.sum() / y_f.sum(),
            "MAE vs prob, all cand.": np.abs(err).mean(),
        }
    )
print(
    f"future: {len(y_f)} ads, {y_f.sum()} clicks; prob log-loss {ref_f.mean():.4f}, "
    f"NE {ref_f.mean() / h_f:.4f}, AUC {roc_auc_score(y_f, future['prob']):.4f}, "
    f"Σ prob / clicks {future['prob'].sum() / y_f.sum():.3f}"
)
print(pd.DataFrame(rows).set_index("model").round(4).to_string())

below = future["feature_2"] < past["feature_2"].min()
print(
    f"future ads with feature_2 below the past minimum ({past['feature_2'].min():.3f}): "
    f"{below.sum()} of {len(future)}; their click rate {future.loc[below, 'click'].mean():.3f} "
    f"vs {future.loc[~below, 'click'].mean():.3f} for the rest"
)
m3_past = fit(SPECS["M3 bidder + f2"], past)
ci = m3_past.conf_int().loc["feature_2"]
print(
    f"M3 fitted on the past: feature_2 slope {m3_past.params['feature_2']:.2f} "
    f"(95 % CI {ci[0]:.2f}–{ci[1]:.2f}); on all train {model.params['feature_2']:.2f}; formula 4"
)
for label, pr in [
    ("prob", future["prob"].to_numpy()),
    ("M3 from the past", m3_past.predict(future).to_numpy()),
]:
    for part, mask in [("below past range", below.to_numpy()), ("inside", ~below.to_numpy())]:
        pp, yy = pr[mask], y_f[mask]
        print(
            f"  {label:17s} {part:17s}: Σ p̂ {pp.sum():5.1f} vs clicks {yy.sum():3d}, "
            f"z = {(yy.sum() - pp.sum()) / np.sqrt((pp * (1 - pp)).sum()):+.2f}"
        )

# %% [markdown]
# **The same pipeline on random splits over the whole day (nested CV).** Outer loop: 5 folds,
# stratified by bidder × click, drawn from the whole day, so the train and held-out parts share
# one distribution. In each outer fold the whole pipeline (inner CV, tuning, the selection rule)
# runs on the 80 % and the model it chooses is scored on the 20 %. This is an unbiased estimate
# of the *procedure* inside the training range, and it shows how stable the selection is. Same
# sizes as the temporal holdout, so the two differ only in random vs temporal split.

# %%
outer = StratifiedKFold(5, shuffle=True, random_state=100)
p_nested = np.full(len(d), np.nan)
chosen_per_fold = []
for k, (tr, te) in enumerate(outer.split(d, strata(d))):
    part_tr, part_te = d.iloc[tr], d.iloc[te]
    _, chosen_k = select(part_tr, oof_predictions("random", part_tr, n_rep=10))
    chosen_per_fold.append(chosen_k)
    p_nested[te] = LEARNERS[chosen_k](part_tr)(part_te)
assert not np.isnan(p_nested).any()
print("chosen in each outer fold:", chosen_per_fold)

loss_nested = row_log_loss(y_d, p_nested)
fut_chosen = LEARNERS[chosen_past](past)(future)
loss_fut = row_log_loss(y_f, fut_chosen)
compare = pd.DataFrame(
    {
        "random, nested (whole day)": {
            "held-out ads": len(d),
            "clicks": int(y_d.sum()),
            "log_loss": loss_nested.mean(),
            "prob log_loss (floor)": ref_row.mean(),
            "excess vs prob": (loss_nested - ref_row).mean(),
            "excess se": (loss_nested - ref_row).std(ddof=1) / np.sqrt(len(d)),
            "AUC": roc_auc_score(y_d, p_nested),
            "Σ p̂ / clicks": p_nested.sum() / y_d.sum(),
        },
        "temporal holdout (evening)": {
            "held-out ads": len(y_f),
            "clicks": int(y_f.sum()),
            "log_loss": loss_fut.mean(),
            "prob log_loss (floor)": ref_f.mean(),
            "excess vs prob": (loss_fut - ref_f).mean(),
            "excess se": (loss_fut - ref_f).std(ddof=1) / np.sqrt(len(y_f)),
            "AUC": roc_auc_score(y_f, fut_chosen),
            "Σ p̂ / clicks": fut_chosen.sum() / y_f.sum(),
        },
    }
)
print(compare.round(4).to_string())
for b in BIDDERS:
    m = (d["bidder_id"] == b).to_numpy()
    pp = p_nested[m]
    print(
        f"nested, bidder {b}: Σ p̂ {pp.sum():.1f} vs clicks {y_d[m].sum()}, "
        f"z = {(y_d[m].sum() - pp.sum()) / np.sqrt((pp * (1 - pp)).sum()):+.2f}"
    )

# %% [markdown]
# **Finding 3.1.6a (nested random CV).**
#
# - **Inside the training range, the whole procedure performs as CV promised:** log-loss 0.641,
#   0.004 above the floor (se 0.002), and the total predicted clicks equal the observed ones
#   (Σ p̂ / clicks 1.000).
# - **But the procedure is not stable in what it chooses: all five outer folds pick M2 (no
#   bidder), not M3.** With 800 instead of 1,000 rows, the per-advertiser calibration check has
#   less power, M2's miss for C stays just under |z| = 2, and M2 wins as the simplest. Pooled over
#   the folds, its known flaw is back: C is over-predicted (46.1 vs 35 clicks, z = −2.01), and A
#   is under-predicted (33.8 vs 39, z = +1.02). The choice of M3 on the full data rests on a
#   borderline criterion (z = −2.01 in 3.1.2). The verification against prob (3.1.3) and the
#   structural argument (advertisers differ) back M3, but the rule alone does not reliably
#   deliver it (review log R23).
# - **Random vs temporal split, same pipeline, same 80/20 sizes:** excess log-loss 0.004 vs 0.058
#   and Σ p̂ / clicks 1.00 vs 1.56. The shift in distribution, not the amount of data, drives the
#   error: one stretch of the day outside the training conditions costs ≈ 15× more than random
#   held-out data.

# %% [markdown]
# **Finding 3.1.6.** The holdout shows something CV could not: **what happens when production
# moves outside the conditions the model was trained on.**
#
# - **The future is unlike the past.** The past runs 02:10–19:37 (800 ads, 327 clicks), the
#   future 19:38–23:59 (200 ads, 53 clicks). The evening is when feature_2 falls (daily cycle):
#   the past spans 2.059–2.271, the future 1.988–2.158, and **64 of the 200 future ads lie below
#   anything the past saw**. Their click rate is 0.188, against 0.301 for the rest.
# - **On the past alone, the pipeline picks M1 (bidder only).** Within the past range, feature_2
#   varies too little for its effect to be pinned down: M3's slope is 2.36 (95 % CI −0.86 to
#   5.58), against 4.51 on the whole day (formula: 4). The rule did what it is built to do (the
#   feature didn't pay *on that data*), but it is the wrong model for the evening.
# - **The cost in the future.** The chosen M1 predicts 56 % more clicks than observed (Σ p̂ /
#   clicks 1.56); excess log-loss over prob 0.058 (se 0.017), NE 0.981. The models with
#   feature_2 do better but still over-predict by ≈ 30 % (excess 0.015–0.019). M3 fitted on the
#   past over-predicts most where it extrapolates (20.8 vs 12 clicks below the past range,
#   z = −2.37; 48.5 vs 41 inside, z = −1.36). prob itself stays within noise (z = −1.27 and
#   −0.25), so the gap comes from our estimate, not from the evening being different.
# - **GBM is the best of all on this holdout** (log-loss 0.549, Σ p̂ / clicks 1.04), although it
#   was the weakest in CV. One explanation would be that trees stay flat outside the training
#   range instead of extending a poorly estimated line, but that is not verified. With 53
#   clicks and one split, it is not a reason to change the model (review log R22).
#
# **What it means for production.** The error depends on whether the traffic stays inside the
# range the model was trained on:
#
# - **inside**: as in CV, log-loss ≈ 0.002–0.007 above the floor, calibrated per advertiser;
# - **outside** (a time of day, a season or a context missing from the training window):
#   calibration can be off by tens of percent, here +30 % with feature_2 and +56 % without.
#
# The final model is trained on the whole day (feature_2 1.988–2.271), so the test night
# (1.983–2.091) is almost inside its range. The bias there is milder (−0.013, 3.2.1). This
# holdout is therefore a pessimistic scenario for our final model, but a realistic one for a
# system trained on a partial cycle. The lessons: train on at least one full cycle, ideally
# several days; monitor calibration by segment (hour of day, advertiser); retrain regularly.

# %% [markdown]
# ### 3.1.7 What error to expect in production: all views
#
# 1. **Temporal holdout** (3.1.6): the headline; the most production-like, but 200 ads.
# 2. **Cross-validation** (3.1.2): precise, but inside the train hours.
# 3. **Estimation uncertainty of each prediction**: refit on 1,000 bootstrap resamples of the
#    displayed ads; the spread of the predictions for every candidate (no assumption about prob).
# 4. **Probability error vs prob** on all candidates (3.1.3; assumes prob is the truth).
# 5. **Stress test on the test period** (00:00–02:09, before train, night hours at the low end of
#    feature_2). Not representative of production; it shows how the model behaves at the edge
#    of its data. The displayed test ad is reconstructed with the formula on ÷10 features
#    (3.0.2), so this rests on that check.

# %%
rng = np.random.default_rng(0)
boot = np.empty((1000, len(train)))
for i in range(len(boot)):
    sample = d.iloc[rng.integers(0, len(d), len(d))]
    boot[i] = fit(SPECS[CHOSEN], sample).predict(train).to_numpy()
boot_sd = boot.std(axis=0)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
covered = (train["prob"].to_numpy() >= lo) & (train["prob"].to_numpy() <= hi)
print("bootstrap sd of the prediction, by bidder (median / max):")
print(
    pd.Series(boot_sd)
    .groupby(train["bidder_id"].to_numpy())
    .agg(["median", "max"])
    .round(4)
    .to_string()
)
print(f"prob inside the 95 % bootstrap interval for {covered.mean():.1%} of the candidates")
err_all = p_all.to_numpy() - train["prob"].to_numpy()
print(
    f"|p̂ − prob| over all candidates: mean {np.abs(err_all).mean():.4f}, "
    f"95th pct {np.quantile(np.abs(err_all), 0.95):.4f}; relative mean "
    f"{np.mean(np.abs(err_all) / train['prob']):.1%}"
)

# %%
td = test[test["displayed"] == 1].copy()
td["p_hat"] = model.predict(td).to_numpy()
y_t = td["click"].to_numpy()
rows = []
for label, col in [("our model (M3)", "p_hat"), ("formula prob (÷10)", "prob_div10")]:
    rows.append(
        {
            "predictor": label,
            **scores(y_t, td[col].to_numpy()),
            "Σ predicted clicks": td[col].sum(),
            "observed clicks": int(y_t.sum()),
        }
    )
print(pd.DataFrame(rows).set_index("predictor").round(4).to_string())
ex = row_log_loss(y_t, td["p_hat"].to_numpy()) - row_log_loss(y_t, td["prob_div10"].to_numpy())
print(
    f"excess log-loss vs formula on test: {ex.mean():.4f} (se {ex.std(ddof=1) / 10:.4f}, n = 100)"
)
p_sum = td["p_hat"].to_numpy()
print(
    f"observed clicks 28 vs predicted {p_sum.sum():.1f}: z = "
    f"{(y_t.sum() - p_sum.sum()) / np.sqrt((p_sum * (1 - p_sum)).sum()):.2f}"
)

# %% [markdown]
# **Finding 3.1.7: expected error in production.**
#
# | View | Measure | Value | Assumes |
# |---|---|---|---|
# | 1. temporal holdout (3.1.6) | pipeline rerun on 02:10–19:37 → chose M1; excess log-loss in 19:38–23:59 | 0.058 (M1), 0.015–0.019 (feature_2 models) | prob = floor |
# | | Σ p̂ / clicks in the future | 1.56 (M1), ≈ 1.30 (feature_2 models), prob 1.11 | nothing |
# | 2. CV, displayed ads | log-loss (random CV / time blocks) | 0.640 / 0.644 | nothing |
# | | NE / AUC (random CV) | 0.963 / 0.621 | nothing |
# | | floor: prob on the same rows (log-loss, NE, AUC) | 0.638, 0.960, 0.628 | prob = truth |
# | | Brier score | 0.226 | nothing |
# | 3. estimation uncertainty | bootstrap sd of p̂, median (B / A, C) | 0.022 / 0.037 | the model form |
# | 4. vs prob, all candidates | mean \|p̂ − prob\| (95th pct) | 0.0086 (0.024), 3.0 % relative | prob = truth |
# | | auctions with a different winner | 27 of 1,000 | prob = truth |
# | 5. stress test (test period) | log-loss, ours vs formula | 0.574 vs 0.576 (Δ −0.001, se 0.003) | ÷10 reconstruction |
# | | predicted vs observed clicks | 26.1 vs 28 (z = 0.44) | ÷10 reconstruction |
#
# How to read it:
#
# - **Most of the log-loss is irreducible.** A click is a coin flip even with the exact
#   probability: perfect probabilities give 0.638, our model 0.640–0.644. The error *our
#   estimate* adds is small, ≈ 0.002–0.007 nats per impression.
# - **In probability terms**, plan with the bootstrap: a single prediction has an sd of about
#   0.022 (B) to 0.037 (A, C), i.e. ≈ 5 % of B's typical probability (median 0.45) and ≈ 14 %
#   of A's and C's (≈ 0.26); a 95 % band is about twice that. The realised error against prob (0.009) is smaller. That is one draw of the
#   estimation noise, and a lucky one, not a promise.
# - **Two regimes.** Inside the training range, the CV numbers apply. Outside it, the holdout
#   (3.1.6) shows that calibration can be off by ≈ 30 %. That is the main production risk for
#   a model trained on a short window.
# - **The stress test** (the test night, almost inside the final model's range) is mild: log-loss
#   equal to the formula's on the 100 displayed ads, 26.1 predicted vs 28 clicks. Across all
#   265 candidates, however, p̂ is systematically low by ≈ 0.013 at the low end of feature_2
#   (3.2.1).
# - **For production** one would refit on train + test before deploying: the night data fill
#   exactly the thin region where the model is biased. Not done for 3.2, because the test
#   auctions are what we predict.
#
# Not covered by these numbers, and the larger risks in production:
#
# - **input changes**: the test file came on a 10× scale. Fed raw, any model gives nonsense
#   (prob = 1 everywhere, 3.0.2). Production needs input monitoring.
# - **a new advertiser** has no bidder term. A fallback is needed (e.g. the average advertiser).
# - **thin regions of the input**: where training data are sparse, the error is systematic, not
#   random. The test hours sit at the low end of feature_2, and there p̂ is ≈ 0.013 too low
#   (≈ 8 % relative, 3.2.1). The bootstrap sd covers it, but it doesn't average out across
#   auctions; it biases the total.
# - **changes of ad quality within an advertiser** (feature_1) are not used by M3.
# - **drift**: one day of data. The daily cycle is captured through feature_2, but nothing
#   longer than that.
# - **feedback loop**: the model decides which ads get shown, so it decides where labels come
#   from. Keep a small random exploration share.

# %% [markdown]
# ## 3.2 Test auctions
#
# ### 3.2.1 Predicted click probabilities
#
# The chosen model M3, fitted on all 1,000 displayed train ads, applied to all 265 test
# candidates (features ÷10, 3.0.3). The formula prob on ÷10 features is shown next to it as a
# reference (it rests on the 3.0.2 check). Predictions are saved to `data/processed/`.

# %%
test["p_hat"] = model.predict(test).to_numpy()
assert test["p_hat"].between(0, 1, inclusive="neither").all() and len(test) == 265
summary_32 = test.groupby("bidder_id").agg(
    n=("p_hat", "size"),
    p_hat_mean=("p_hat", "mean"),
    p_hat_min=("p_hat", "min"),
    p_hat_max=("p_hat", "max"),
    formula_mean=("prob_div10", "mean"),
)
summary_32["MAE vs formula"] = (
    (test["p_hat"] - test["prob_div10"]).abs().groupby(test["bidder_id"]).mean()
)
print(summary_32.round(4).to_string())
print(
    f"all test candidates: MAE vs formula {np.abs(test['p_hat'] - test['prob_div10']).mean():.4f}"
)
f2_tr, f2_te = d["feature_2"], test["feature_2"]
print(
    f"feature_2: train displayed {f2_tr.min():.3f}–{f2_tr.max():.3f} (5th pct "
    f"{f2_tr.quantile(0.05):.3f}); test {f2_te.min():.3f}–{f2_te.max():.3f}; "
    f"test rows below the train 5th pct: {(f2_te < f2_tr.quantile(0.05)).mean():.0%}"
)
gap_f2 = (test["p_hat"] - test["prob_div10"]).groupby(pd.cut(test["feature_2"], 4)).mean()
print("mean p̂ − formula by test feature_2 bin:", gap_f2.round(4).to_dict())
gap_tr = (p_all - train["prob"]).groupby(pd.qcut(train["feature_2"], 4)).mean()
print("train, all candidates: mean p̂ − prob by feature_2 quartile:", gap_tr.round(4).to_dict())
test[["auction_id", "bidder_id", "bid", "feature_1", "feature_2", "p_hat"]].to_csv(
    DATA_PROCESSED / "part3_test_predictions.csv", index=False
)
test[["auction_id", "bidder_id", "bid", "p_hat"]].head(6)

# %% [markdown]
# **Finding 3.2.1.** Test probabilities are lower than in train: mean p̂ A 0.152, B 0.294, C
# 0.143. The test hours are night-time, with low feature_2 (the daily cycle, Part 2.1). The order
# of the advertisers is the same as in train. Against the formula, the error is 0.013 on average,
# and it is **systematic**: p̂ is too low by 0.012–0.013 in every feature_2 bin. The cause is the
# test's position. Test feature_2 (1.983–2.091) is inside the training range, but in its sparse
# low end: 52 % of test rows lie below the train 5th percentile (2.043). There, a small error in
# the fitted slope (4.51 vs 4.0; its CI 2.46–6.56 covers 4) moves the prediction most. Train shows
# the same pattern (mean p̂ − prob −0.010 in the lowest feature_2 quartile, +0.005 in the
# highest). It is estimation error, visible where data are thin, not a different regime: on the
# displayed test ads the model still matches the formula in log-loss (3.1.6).

# %% [markdown]
# ### 3.2.2 Expected total revenue
#
# The test auctions are run as online auctions (Part 2 rules) with **our** p̂ in place of
# `prob`: rank by bid × p̂, price per click = (bid × p̂)₂ / p̂₁, paid only on a click. The
# expected revenue of an auction is price × p̂₁ = (bid × p̂)₂, the runner-up's score. A single
# bidder pays 0 (R14). Revenue is in the bid currency, charged per click, as in Part 2.5.
#
# Uncertainty, two sources:
#
# - **clicks**: given the probabilities, the realized revenue is a sum of Bernoulli outcomes;
#   sd = √Σ price² · p̂(1 − p̂);
# - **the model**: refit M3 on 1,000 bootstrap resamples of the displayed train ads and rerun
#   the auctions (winners and prices change with p̂).

# %%
res_hat = online_auctions(test, "p_hat")
assert (res_hat["n_tied"] <= 1).all()  # no tie at the top score
exp_rev = res_hat["expected_revenue"].sum()
click_sd = np.sqrt(
    (res_hat["price"] ** 2 * res_hat["winner_prob"] * (1 - res_hat["winner_prob"])).sum()
)
n_single = int((res_hat["n_bidders"] == 1).sum())
print(f"expected total revenue (our model): {exp_rev:,.2f}  (± {click_sd:.1f} sd from clicks)")
print(
    f"auctions: {len(res_hat)}, single-bidder (price 0): {n_single}, "
    f"expected clicks Σ p̂₁ = {res_hat['winner_prob'].sum():.1f}"
)
win_share_hat = res_hat[[f"win_{b}" for b in BIDDERS]].mean().rename("win share")
print(win_share_hat.round(3).to_string())

# %%
rng = np.random.default_rng(1)
boot_rev = np.empty(1000)
boot_true = np.empty(1000)
for i in range(len(boot_rev)):
    m_b = fit(SPECS[CHOSEN], d.iloc[rng.integers(0, len(d), len(d))])
    t_b = test.assign(p_b=m_b.predict(test).to_numpy())
    r_b = online_auctions(t_b, "p_b")
    boot_rev[i] = r_b["expected_revenue"].sum()
    # the same allocation and prices, valued with the formula prob of each winner (R19)
    p_true = test.pivot(index="auction_id", columns="bidder_id", values="prob_div10")[list(BIDDERS)]
    shares = r_b[[f"win_{b}" for b in BIDDERS]].to_numpy()
    boot_true[i] = (
        r_b["price"].to_numpy() * (shares * np.nan_to_num(p_true.to_numpy())).sum(1)
    ).sum()
lo_b, hi_b = np.percentile(boot_rev, [2.5, 97.5])
print(
    f"bootstrap (model uncertainty): sd {boot_rev.std():.1f}, 95 % interval {lo_b:,.1f}–{hi_b:,.1f}"
)
total_sd = np.sqrt(boot_rev.var() + click_sd**2)
print(f"combined sd (model + clicks): {total_sd:.1f}")

# %% [markdown]
# **Finding 3.2.2.** **Expected total revenue of the 100 test auctions: 301.5** (per-click
# charging, in bid units). 26.2 clicks are expected (28 were observed historically, 3.0.2).
# The 5 single-bidder auctions contribute 0. Our model shows B 78 %, A 15 %, C 7 % of the
# auctions.
#
# Uncertainty: from the model (bootstrap) sd 50.0, 95 % interval 210.9–406.3; from the clicks sd
# 65.7; combined sd ≈ 83. One test period is only 100 auctions and ≈ 26 clicks, so the realized
# revenue can easily land ±160 (≈ 2 sd) from the expectation. The figure is an expectation, not a
# forecast of a single outcome.

# %% [markdown]
# ### 3.2.3 Checks: is the expected revenue optimistic, and how does it compare?
#
# Ranking by p̂ favours ads whose p̂ is too high (winner's curse), so revenue valued with our
# own p̂ may sit above what the same auctions earn (R19). With the formula prob on ÷10 features
# (3.0.2) as the truth, our allocation and prices can be valued independently:
# true expected revenue = Σ price × prob(winner). Also shown: the historical auctions (ranked by
# the formula prob) and their realized revenue from the observed test clicks.

# %%
shares_hat = res_hat[[f"win_{b}" for b in BIDDERS]].to_numpy()
p_true_w = test.pivot(index="auction_id", columns="bidder_id", values="prob_div10")[list(BIDDERS)]
true_of_ours = (
    res_hat["price"].to_numpy() * (shares_hat * np.nan_to_num(p_true_w.to_numpy())).sum(1)
).sum()
res_hist = online_auctions(test, "prob_div10")
clicks_w = test.pivot(index="auction_id", columns="bidder_id", values="click")[list(BIDDERS)]
shares_hist = res_hist[[f"win_{b}" for b in BIDDERS]].to_numpy()
realized_hist = (
    res_hist["price"].to_numpy() * (shares_hist * np.nan_to_num(clicks_w.to_numpy())).sum(1)
).sum()
same_winner = shares_hat.argmax(1) == shares_hist.argmax(1)
checks = pd.Series(
    {
        "ours, valued with our p̂ (the answer)": exp_rev,
        "ours, valued with formula prob": true_of_ours,
        "historical (formula prob), expected": res_hist["expected_revenue"].sum(),
        "historical (formula prob), realized from test clicks": realized_hist,
    }
)
print(checks.round(2).to_string())
print(
    f"optimism of the self-valuation, this fit: {exp_rev - true_of_ours:+.2f} "
    f"({(exp_rev - true_of_ours) / true_of_ours:+.1%})"
)
gap = boot_rev - boot_true
print(
    f"optimism over 1,000 bootstrap refits: mean {gap.mean():+.2f} "
    f"({gap.mean() / boot_true.mean():+.1%}), share of refits with gap > 0: {(gap > 0).mean():.1%}"
)
print(f"same winner as the historical auction: {same_winner.sum()} of {len(same_winner)}")

# %% [markdown]
# **Finding 3.2.3.**
#
# - **No sign of optimism; the self-valuation is, if anything, low.** Valued with the formula
#   prob, our auctions earn 316.7, 5 % *more* than our own estimate (301.5). Over 1,000 bootstrap
#   refits the self-valuation is on average 3 % below the formula valuation, and it is above it
#   in only 37 % of refits. The winner's-curse effect (R19) is swamped by the systematic
#   under-prediction at low feature_2 (3.2.1): a lower p̂₁ means a lower expected payment p̂₁ ×
#   price. The curse also needs room to act: our model picks the **same winner as the historical
#   auction in 99 of 100** test auctions.
# - **Comparison with the historical auctions** (ranked by the formula prob): expected 326.7,
#   realized from the observed test clicks 319.2. Our expectation (301.5) lies 0.2–0.3 sd from
#   either, well inside the uncertainty above.
# - Caveat: both checks use the formula on ÷10 features as the truth for test (3.0.2).
#
# **Answer to 3.2.2.** Expected total revenue ≈ **301.5**, with a 95 % band of roughly 140–460
# (model and click noise together). It is probably a little low (by ≈ 15, the formula
# valuation), because the model under-predicts at the night-time feature_2 values of the test.
