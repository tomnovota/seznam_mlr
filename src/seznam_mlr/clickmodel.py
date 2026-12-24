"""Part 3 click model: candidate learners, cross-validation and the selection rule.

A *learner* takes a training frame (one row per displayed ad: bidder_id, feature_1, feature_2,
click) and returns a ``predict(frame) -> np.ndarray`` of click probabilities. All randomness uses
fixed seeds, so results are reproducible; folds run in parallel (joblib), each worker limited to
one thread so the tree models don't oversubscribe the CPU.
"""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from seznam_mlr.data import BIDDERS
from seznam_mlr.model import fit_logistic_l2, predict_logistic

Predictor = Callable[[pd.DataFrame], np.ndarray]
Learner = Callable[[pd.DataFrame], Predictor]

# The other model's prob, recovered exactly on train (N03 §2.1.2).
FORMULA_W1 = {"A": 0.2, "B": 0.5, "C": 0.1}


def formula_prob(df: pd.DataFrame, f1: str = "feature_1", f2: str = "feature_2") -> pd.Series:
    """prob = σ(−10 + 4 · feature_2 + w_bidder · feature_1)."""
    return expit(-10 + 4 * df[f2] + df["bidder_id"].map(FORMULA_W1) * df[f1])


# --- metrics -------------------------------------------------------------------------------


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Log-loss of each row (natural log); p clipped away from 0 and 1."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {"log_loss": float(row_log_loss(y, p).mean()), "brier": float(np.mean((y - p) ** 2))}


def calibration_z(y: np.ndarray, p: np.ndarray) -> float:
    """(observed − predicted clicks) / sd under Bernoulli(p)."""
    return float((y.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum()))


# --- learners ------------------------------------------------------------------------------

SPECS = {
    "M0 constant": "click ~ 1",
    "M1 bidder": "click ~ C(bidder_id)",
    "M2 f1 + f2 (no bidder)": "click ~ feature_1 + feature_2",
    "M3 bidder + f2": "click ~ C(bidder_id) + feature_2",
    "M4 bidder + f1 + f2": "click ~ C(bidder_id) + feature_1 + feature_2",
    "M5 bidder × f1 + f2": "click ~ C(bidder_id) + C(bidder_id):feature_1 + feature_2",
}


def fit_glm(formula: str, data: pd.DataFrame, weights: np.ndarray | None = None):
    """Binomial GLM with logit link; ``weights`` are frequency-like weights (sensitivity only)."""
    return smf.glm(formula, data, family=sm.families.Binomial(), var_weights=weights).fit()


def glm_learner(formula: str) -> Learner:
    def learn(df: pd.DataFrame) -> Predictor:
        m = fit_glm(formula, df)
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
M6_LAMBDAS = (0.1, 0.3, 1, 3, 10, 30, 100, 1000)


def learn_m6(df: pd.DataFrame, lam: float | None = None) -> Predictor:
    """M5's per-bidder feature_1 slopes shrunk towards a common slope by L2 penalty ``lam``.
    If ``lam`` is None it is chosen by an inner stratified 5-fold CV on ``df`` only."""
    X, y = design_m6(df), df["click"].to_numpy()
    if lam is None:
        inner = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, strata(df)))
        cv_loss = {
            lam_: sum(
                row_log_loss(
                    y[te],
                    predict_logistic(X[te], fit_logistic_l2(X[tr], y[tr], lam_ * M6_PENALISED)),
                ).sum()
                for tr, te in inner
            )
            for lam_ in M6_LAMBDAS
        }
        lam = min(cv_loss, key=cv_loss.get)
    beta = fit_logistic_l2(X, y, lam * M6_PENALISED)

    def predict(new: pd.DataFrame) -> np.ndarray:
        return predict_logistic(design_m6(new), beta)

    predict.lam, predict.beta = lam, beta
    return predict


GBM_GRID = [
    {"max_depth": depth, "learning_rate": lr, "min_samples_leaf": leaf}
    for depth in (1, 2, 3)
    for lr in (0.03, 0.1)
    for leaf in (20, 50)
]


def _gbm_X(new: pd.DataFrame) -> np.ndarray:
    codes = new["bidder_id"].map({"A": 0, "B": 1, "C": 2})
    return np.column_stack([new["feature_1"], new["feature_2"], codes])


def _gbm(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        **params,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=20,
        categorical_features=[2],
        random_state=0,
    )


def learn_gbm(df: pd.DataFrame) -> Predictor:
    """Gradient-boosted trees; depth, learning rate and leaf size chosen by an inner stratified
    3-fold CV on ``df`` only, the number of trees by early stopping."""
    X, y = _gbm_X(df), df["click"].to_numpy()
    inner = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, strata(df)))
    cv_loss = [
        sum(
            row_log_loss(y[te], _gbm(g).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]).sum()
            for tr, te in inner
        )
        for g in GBM_GRID
    ]
    params = GBM_GRID[int(np.argmin(cv_loss))]
    clf = _gbm(params).fit(X, y)

    def predict(new: pd.DataFrame) -> np.ndarray:
        return clf.predict_proba(_gbm_X(new))[:, 1]

    predict.params = params
    return predict


LEARNERS: dict[str, Learner] = {name: glm_learner(f) for name, f in SPECS.items()}
LEARNERS["M6 bidder × f1 + f2, shrunk"] = learn_m6
LEARNERS["GBM f1, f2, bidder"] = learn_gbm
COMPLEXITY = list(LEARNERS)  # the insertion order = simple → complex

# --- cross-validation and selection ----------------------------------------------------------


def cv_folds(
    scheme: str, data: pd.DataFrame, n_rep: int = 20
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (repeat, train positions, test positions).

    ``random``: 5-fold stratified by bidder × click, repeated ``n_rep`` times with seeds 0..n_rep−1.
    ``time blocks``: 5 contiguous blocks of ``data`` (which must be sorted by time), each held
    out once.
    """
    if scheme == "random":
        for rep in range(n_rep):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            for tr, te in skf.split(data, strata(data)):
                yield rep, tr, te
    elif scheme == "time blocks":
        positions = np.arange(len(data))
        for te in np.array_split(positions, 5):
            yield 0, np.setdiff1d(positions, te), te
    else:
        raise ValueError(f"unknown scheme {scheme!r}")


def _fit_fold(learners: dict[str, Learner], train: pd.DataFrame, test: pd.DataFrame) -> dict:
    with threadpool_limits(1):
        return {name: learn(train)(test) for name, learn in learners.items()}


def oof_predictions(
    scheme: str,
    data: pd.DataFrame,
    n_rep: int = 20,
    learners: dict[str, Learner] | None = None,
    n_jobs: int = -1,
) -> dict[str, np.ndarray]:
    """Out-of-fold predictions for every learner: an array (repeats, rows) per learner."""
    learners = LEARNERS if learners is None else learners
    folds = list(cv_folds(scheme, data, n_rep))
    n_rep_out = max(rep for rep, _, _ in folds) + 1
    fitted = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(learners, data.iloc[tr], data.iloc[te]) for _, tr, te in folds
    )
    out = {name: np.full((n_rep_out, len(data)), np.nan) for name in learners}
    for (rep, _, te), preds in zip(folds, fitted, strict=True):
        for name, p in preds.items():
            out[name][rep, te] = p
    assert not any(np.isnan(a).any() for a in out.values()), "a row without an OOF prediction"
    return out


def select(
    data: pd.DataFrame, oof_random: dict[str, np.ndarray], complexity: list[str] | None = None
) -> tuple[pd.DataFrame, str]:
    """The selection rule of N04 §3.1.2, on random-CV out-of-fold predictions:

    (1) mean log-loss within one standard error of the best (paired SE over rows);
    (2) calibrated for every advertiser, |z| < 2;
    (3) the simplest model passing both (order of ``complexity``, default ``COMPLEXITY``).
    """
    complexity = COMPLEXITY if complexity is None else complexity
    y = data["click"].to_numpy()
    loss = {n: row_log_loss(y, p).mean(axis=0) for n, p in oof_random.items()}
    best = min(loss, key=lambda n: loss[n].mean())
    table = pd.DataFrame(
        {
            n: {
                "Δ log-loss vs best": (loss[n] - loss[best]).mean(),
                "se of Δ": (loss[n] - loss[best]).std(ddof=1) / np.sqrt(len(y)),
            }
            for n in oof_random
        }
    ).T
    for b in BIDDERS:
        m = (data["bidder_id"] == b).to_numpy()
        for n, pred in oof_random.items():
            table.loc[n, f"z {b}"] = calibration_z(y[m], pred.mean(axis=0)[m])
    table["(1) within 1 SE"] = table["Δ log-loss vs best"] <= table["se of Δ"]
    z_cols = [f"z {b}" for b in BIDDERS]
    table["(2) calibrated per advertiser"] = table[z_cols].abs().max(axis=1) < 2
    passing = [
        n
        for n in complexity
        if n in table.index
        and table.loc[n, "(1) within 1 SE"]
        and table.loc[n, "(2) calibrated per advertiser"]
    ]
    if not passing:
        raise ValueError("no model passes the selection rule")
    return table, passing[0]


def nested_cv(
    data: pd.DataFrame, n_outer: int = 5, n_rep_inner: int = 10, seed: int = 100
) -> tuple[np.ndarray, list[str]]:
    """The whole pipeline (inner CV, tuning, selection) inside each outer fold, stratified by
    bidder × click. Returns the held-out prediction of the model chosen in each fold, and the
    choices."""
    p = np.full(len(data), np.nan)
    chosen = []
    outer = StratifiedKFold(n_outer, shuffle=True, random_state=seed)
    for tr, te in outer.split(data, strata(data)):
        part_tr = data.iloc[tr]
        _, name = select(part_tr, oof_predictions("random", part_tr, n_rep=n_rep_inner))
        chosen.append(name)
        p[te] = LEARNERS[name](part_tr)(data.iloc[te])
    return p, chosen


def _boot_chunk(formula: str, data: pd.DataFrame, new: pd.DataFrame, idx: list) -> np.ndarray:
    with threadpool_limits(1):
        return np.array([fit_glm(formula, data.iloc[i]).predict(new).to_numpy() for i in idx])


def bootstrap_predictions(
    formula: str,
    data: pd.DataFrame,
    new: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 0,
    n_jobs: int = -1,
) -> np.ndarray:
    """Refit the GLM ``formula`` on ``n_boot`` bootstrap resamples of ``data`` (rows drawn with
    replacement, seed ``seed``) and predict ``new``: an array (n_boot, len(new))."""
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(data), len(data)) for _ in range(n_boot)]
    chunks = [idx[i : i + 50] for i in range(0, n_boot, 50)]
    parts = Parallel(n_jobs=n_jobs)(delayed(_boot_chunk)(formula, data, new, c) for c in chunks)
    return np.vstack(parts)
