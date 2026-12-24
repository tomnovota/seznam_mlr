import numpy as np
import pandas as pd
import pytest

from seznam_mlr.auction import run_online_auctions_long, win_shares_long
from seznam_mlr.cache import cached
from seznam_mlr.clickmodel import (
    LEARNERS,
    calibration_z,
    cv_folds,
    design_m6,
    fit_glm,
    learn_m6,
    oof_predictions,
    row_log_loss,
    select,
    strata,
)


@pytest.fixture
def ads():
    """Synthetic displayed ads: logit p = −2 + 1·f2 + bidder effect; true p in column p_true."""
    rng = np.random.default_rng(3)  # a seed where the truth is calibrated per bidder (|z| < 1)
    n = 600
    bidder = rng.choice(["A", "B", "C"], size=n, p=[0.2, 0.6, 0.2])
    f1 = rng.normal(1.5, 0.3, n)
    f2 = rng.normal(2.1, 0.1, n)
    eta = -2 + 1.0 * f2 + np.select([bidder == "B", bidder == "C"], [0.8, -0.1], 0.0)
    click = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return pd.DataFrame(
        {
            "bidder_id": bidder,
            "feature_1": f1,
            "feature_2": f2,
            "click": click,
            "p_true": 1 / (1 + np.exp(-eta)),
        }
    )


def test_row_log_loss_hand_values():
    assert row_log_loss(np.array([1.0]), np.array([0.5]))[0] == pytest.approx(np.log(2))
    assert row_log_loss(np.array([0.0]), np.array([0.25]))[0] == pytest.approx(-np.log(0.75))
    assert np.isfinite(row_log_loss(np.array([1.0]), np.array([0.0]))[0])  # clipped


def test_calibration_z_hand_value():
    # 4 rows with p = 0.5: expected 2 clicks, sd 1; 4 observed → z = 2.
    assert calibration_z(np.ones(4), np.full(4, 0.5)) == pytest.approx(2.0)


def test_random_folds_cover_each_row_once_per_repeat_and_keep_strata(ads):
    folds = list(cv_folds("random", ads, n_rep=2))
    assert len(folds) == 10
    for rep in range(2):
        held = np.concatenate([te for r, _, te in folds if r == rep])
        assert np.array_equal(np.sort(held), np.arange(len(ads)))
    share = strata(ads).value_counts(normalize=True)
    _, _, te = folds[0]
    assert (strata(ads.iloc[te]).value_counts(normalize=True) - share).abs().max() < 0.03


def test_time_blocks_are_contiguous(ads):
    blocks = [te for _, _, te in cv_folds("time blocks", ads)]
    assert all(np.array_equal(te, np.arange(te[0], te[-1] + 1)) for te in blocks)
    with pytest.raises(ValueError):
        list(cv_folds("other", ads))


def test_m6_with_the_largest_grid_penalty_is_m4(ads):
    # λ = 1000 (the top of M6_LAMBDAS) removes the per-bidder deviations: M6 becomes M4.
    m4 = fit_glm("click ~ C(bidder_id) + feature_1 + feature_2", ads).predict(ads).to_numpy()
    m6 = learn_m6(ads, lam=1000)(ads)
    assert np.allclose(m4, m6, atol=1e-3)
    assert design_m6(ads).shape == (len(ads), 8)


def test_oof_predictions_shape_and_no_gaps(ads):
    learners = {k: LEARNERS[k] for k in ["M0 constant", "M3 bidder + f2"]}
    oof = oof_predictions("random", ads, n_rep=2, learners=learners, n_jobs=1)
    assert set(oof) == set(learners)
    assert all(a.shape == (2, len(ads)) and np.isfinite(a).all() for a in oof.values())


def test_select_prefers_simplest_within_rule(ads):
    good = ads["p_true"].to_numpy()[None, :]  # the true probabilities
    y = ads["click"].to_numpy()
    for b in "ABC":  # precondition: the truth passes criterion (2) on this sample
        m = (ads["bidder_id"] == b).to_numpy()
        assert abs(calibration_z(y[m], good[0, m])) < 1
    # "simple" equals the truth except for C, where it predicts far too few clicks.
    simple = good.copy()
    simple[0, (ads["bidder_id"] == "C").to_numpy()] *= 0.3
    table, chosen = select(
        ads, {"simple": simple, "complex": good}, complexity=["simple", "complex"]
    )
    assert not table.loc["simple", "(2) calibrated per advertiser"]
    assert chosen == "complex"
    _, chosen = select(ads, {"a": good, "b": good.copy()}, complexity=["a", "b"])
    assert chosen == "a"  # equal models → the simpler one


def test_long_auction_helpers_hand_example():
    # Auction 0: A 10 × 0.2 = 2, B 4 × 0.6 = 2.4 → B wins, pays 2 / 0.6 per click.
    df = pd.DataFrame(
        {
            "auction_id": [0, 0, 1],
            "bidder_id": ["A", "B", "A"],
            "bid": [10, 4, 5],
            "p": [0.2, 0.6, 0.5],
        }
    )
    res = run_online_auctions_long(df, "p")
    assert res.loc[0, "price"] == pytest.approx(2 / 0.6)
    assert res.loc[1, "price"] == 0  # single bidder
    assert np.array_equal(win_shares_long(df, res), [0.0, 1.0, 1.0])


def test_cache_computes_once_and_reacts_to_params(tmp_path, ads):
    calls = []

    def compute():
        calls.append(1)
        return {"x": 1}

    import seznam_mlr.clickmodel as cm

    kw = {"data": [ads], "modules": [cm], "cache_dir": tmp_path}
    assert cached("t", compute, {"seed": 0}, **kw) == {"x": 1}
    assert cached("t", compute, {"seed": 0}, **kw) == {"x": 1}
    assert len(calls) == 1
    cached("t", compute, {"seed": 1}, **kw)
    cached("t", compute, {"seed": 0}, recompute=True, **kw)
    assert len(calls) == 3
