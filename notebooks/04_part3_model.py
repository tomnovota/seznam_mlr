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
# test set plays no part in choosing or fitting the model (3.1.1–3.1.5). It is used again only
# as the final held-out check (3.1.6) and in Part 3.2.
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
def cv_folds(scheme: str):
    if scheme == "random":
        for rep in range(20):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            for k, (tr, te) in enumerate(skf.split(d, strata(d))):
                yield rep, k, tr, te
    else:
        blocks = np.array_split(np.arange(len(d)), 5)  # d is sorted by time
        for k, te in enumerate(blocks):
            yield 0, k, np.setdiff1d(np.arange(len(d)), te), te


def oof_predictions(scheme: str) -> dict[str, np.ndarray]:
    """Out-of-fold predictions per model: shape (repeats, rows)."""
    n_rep = 20 if scheme == "random" else 1
    out = {name: np.full((n_rep, len(d)), np.nan) for name in LEARNERS}
    for rep, _, tr, te in cv_folds(scheme):
        for name, learn in LEARNERS.items():
            out[name][rep, te] = learn(d.iloc[tr])(d.iloc[te])
    return out


y_d = d["click"].to_numpy()
ref_row = row_log_loss(y_d, d["prob"].to_numpy())
H_BASE = float(row_log_loss(y_d, np.full(len(d), y_d.mean())).mean())  # entropy of base rate
oof, cv_rows = {}, []
for scheme in ["random", "time blocks"]:
    oof[scheme] = oof_predictions(scheme)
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
rand = oof["random"]
loss = {n: row_log_loss(y_d, p).mean(axis=0) for n, p in rand.items()}
best = min(loss, key=lambda n: loss[n].mean())
sel = pd.DataFrame(
    {
        n: {
            "Δ log-loss vs best": (loss[n] - loss[best]).mean(),
            "se of Δ": (loss[n] - loss[best]).std(ddof=1) / np.sqrt(len(d)),
        }
        for n in LEARNERS
    }
).T
p_oof_all = {n: p.mean(axis=0) for n, p in rand.items()}  # OOF prediction, averaged over repeats
for b in BIDDERS:
    m = (d["bidder_id"] == b).to_numpy()
    for n, p in p_oof_all.items():
        sel.loc[n, f"z {b}"] = (y_d[m].sum() - p[m].sum()) / np.sqrt((p[m] * (1 - p[m])).sum())
sel["(1) within 1 SE"] = sel["Δ log-loss vs best"] <= sel["se of Δ"]
sel["(2) calibrated per advertiser"] = sel[[f"z {b}" for b in BIDDERS]].abs().max(axis=1) < 2
print(
    f"best under random CV: {best}; clicks per bidder: "
    f"{d.groupby('bidder_id')['click'].sum().to_dict()}"
)
print(sel.round(3).to_string())
passing = [
    n
    for n in COMPLEXITY
    if sel.loc[n, "(1) within 1 SE"] and sel.loc[n, "(2) calibrated per advertiser"]
]
CHOSEN = passing[0]
print(f"passing both: {passing}\n(3) simplest → chosen: {CHOSEN}")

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
# ### 3.1.6 What error to expect in production
#
# Four views, from the click data alone to assumptions about `prob`:
#
# 1. **Log-loss per displayed ad** (from 3.1.2, no assumption about prob).
# 2. **Estimation uncertainty of each prediction**: refit on 1,000 bootstrap resamples of the
#    displayed ads; the spread of the predictions for every candidate (no assumption about prob).
# 3. **Probability error vs prob** on all candidates (3.1.3; assumes prob is the truth).
# 4. **A held-out period**: the test auctions (00:00–02:09, before train). The displayed test ad
#    is reconstructed with the formula on ÷10 features (3.0.2), so this rests on that check.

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
# **Finding 3.1.6: expected error in production.**
#
# | View | Measure | Value | Assumes |
# |---|---|---|---|
# | 1. clicks, displayed ads | log-loss (random CV / time blocks) | 0.640 / 0.644 | nothing |
# | | NE / AUC (random CV) | 0.963 / 0.621 | nothing |
# | | floor: prob on the same rows (log-loss, NE, AUC) | 0.638, 0.960, 0.628 | prob = truth |
# | | Brier score | 0.226 | nothing |
# | 2. estimation uncertainty | bootstrap sd of p̂, median (B / A, C) | 0.022 / 0.037 | the model form |
# | 3. vs prob, all candidates | mean \|p̂ − prob\| (95th pct) | 0.0086 (0.024), 3.0 % relative | prob = truth |
# | | auctions with a different winner | 27 of 1,000 | prob = truth |
# | 4. held-out period (test) | log-loss, ours vs formula | 0.574 vs 0.576 (Δ −0.001, se 0.003) | ÷10 reconstruction |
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
# - **On a different period** (the test auctions) the model is as good as the formula. The
#   predicted click count is within noise of the observed one.
#
# Not covered by these numbers, and the larger risks in production:
#
# - **input changes**: the test file came on a 10× scale. Fed raw, any model gives nonsense
#   (prob = 1 everywhere, 3.0.2). Production needs input monitoring.
# - **a new advertiser** has no bidder term. A fallback is needed (e.g. the average advertiser).
# - **changes of ad quality within an advertiser** (feature_1) are not used by M3.
# - **drift**: one day of data. The daily cycle is captured through feature_2, but nothing
#   longer than that.
# - **feedback loop**: the model decides which ads get shown, so it decides where labels come
#   from. Keep a small random exploration share.
