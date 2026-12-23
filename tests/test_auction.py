"""Tests for seznam_mlr.auction: hand-computed examples, edge cases, and scalar vs vectorised."""

import numpy as np
import pandas as pd
import pytest

from seznam_mlr.auction import (
    online_second_price,
    random_tiebreak,
    run_auctions,
    run_online_auctions,
    second_price,
)

NAN = np.nan


def _wide(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["A", "B", "C"])


# --- scalar reference -------------------------------------------------------------------------


def test_hand_computed_three_bidders():
    # The first train auction (id 100): A 16, B 32, C 18 -> B wins and pays 18.
    r = second_price({"A": 16, "B": 32, "C": 18})
    assert r.winners == ("B",)
    assert r.price == 18
    assert r.n_bidders == 3
    assert r.sold


def test_missing_bid_means_absent():
    # Train auction 101: A 20, B missing, C 30 -> C wins and pays 20.
    r = second_price({"A": 20, "B": NAN, "C": 30})
    assert r.winners == ("C",)
    assert r.price == 20
    assert r.n_bidders == 2


def test_single_bidder_pays_zero_or_reserve():
    assert second_price({"A": NAN, "B": 13, "C": None}).price == 0
    assert second_price({"B": 13}, reserve=5).price == 5
    unsold = second_price({"B": 13}, reserve=20)
    assert not unsold.sold and unsold.winners == () and unsold.price == 0


def test_ties_two_and_three_way():
    two = second_price({"A": 10, "B": 10, "C": 4})
    assert two.winners == ("A", "B") and two.price == 10
    three = second_price({"A": 7, "B": 7, "C": 7})
    assert three.winners == ("A", "B", "C") and three.price == 7


def test_reserve_raises_price_only_when_above_second_bid():
    assert second_price({"A": 20, "B": 8}, reserve=5).price == 8
    assert second_price({"A": 20, "B": 8}, reserve=12).price == 12
    assert second_price({"A": 20, "B": 8}, reserve=20).price == 20  # top == r still sells


def test_no_bids_raises():
    with pytest.raises(ValueError):
        second_price({"A": NAN, "B": NAN, "C": NAN})


# --- vectorised -------------------------------------------------------------------------------


def test_run_auctions_hand_computed():
    df = _wide(
        [
            (16, 32, 18),  # B wins, pays 18
            (20, NAN, 30),  # C wins, pays 20
            (NAN, 13, NAN),  # single bidder, pays 0
            (10, 10, 4),  # A/B tie, pays 10
            (7, 7, 7),  # three-way tie, pays 7
        ]
    )
    out = run_auctions(df)
    assert out["price"].tolist() == [18, 20, 0, 10, 7]
    assert out["n_bidders"].tolist() == [3, 2, 1, 3, 3]
    assert out["n_tied"].tolist() == [1, 1, 1, 2, 3]
    assert np.isnan(out.loc[2, "second_bid"])
    assert out["win_A"].tolist() == pytest.approx([0, 0, 0, 0.5, 1 / 3])
    assert out["win_B"].tolist() == pytest.approx([1, 0, 1, 0.5, 1 / 3])
    assert out["win_C"].tolist() == pytest.approx([0, 1, 0, 0, 1 / 3])


def test_run_auctions_reserve_and_unsold():
    out = run_auctions(_wide([(NAN, 13, NAN), (20, 8, NAN), (3, 2, NAN)]), reserve=10)
    assert out["price"].tolist() == [10, 10, 0]
    assert out["sold"].tolist() == [True, True, False]
    assert out.loc[2, ["win_A", "win_B", "win_C"]].sum() == 0


def test_run_auctions_no_bids_raises():
    with pytest.raises(ValueError):
        run_auctions(_wide([(NAN, NAN, NAN)]))


@pytest.mark.parametrize("reserve", [0.0, 5.0, 12.0])
def test_vectorised_matches_scalar_on_random_auctions(reserve):
    # Small integer bids make ties common; ~30 % missing makes single bidders common.
    rng = np.random.default_rng(42)
    bids = rng.integers(1, 15, size=(500, 3)).astype(float)
    bids[rng.random(bids.shape) < 0.3] = NAN
    bids = bids[~np.isnan(bids).all(axis=1)]
    df = _wide([tuple(r) for r in bids])

    out = run_auctions(df, reserve=reserve)
    for i, row in df.iterrows():
        ref = second_price(row.to_dict(), reserve=reserve)
        assert out.loc[i, "price"] == ref.price
        assert out.loc[i, "sold"] == ref.sold
        assert out.loc[i, "n_bidders"] == ref.n_bidders
        winners = tuple(b for b in "ABC" if out.loc[i, f"win_{b}"] > 0)
        assert winners == ref.winners


# --- random tie-break -------------------------------------------------------------------------


def test_random_tiebreak_picks_only_tied_and_is_seeded():
    out = run_auctions(_wide([(16, 32, 18), (10, 10, 4), (7, 7, 7)] * 200))
    w1 = random_tiebreak(out, seed=1)
    assert w1.equals(random_tiebreak(out, seed=1))
    assert (w1.iloc[0::3] == "B").all()
    assert set(w1.iloc[1::3]) == {"A", "B"}
    assert set(w1.iloc[2::3]) == {"A", "B", "C"}
    # Fair: over 200 two-way ties A wins about half (loose bound, fixed seed).
    assert 0.4 < (w1.iloc[1::3] == "A").mean() < 0.6


def test_random_tiebreak_unsold_is_none():
    out = run_auctions(_wide([(3, 2, NAN)]), reserve=10)
    assert random_tiebreak(out).iloc[0] is None


# --- online auctions (bid × prob) -------------------------------------------------------------


def test_online_hand_computed_quality_beats_bid():
    # A bids 10 with p 0.1 (score 1.0); B bids 6 with p 0.5 (score 3.0); C bids 8 with p 0.25
    # (score 2.0). B wins despite the lowest bid and pays 2.0 / 0.5 = 4 per click (≤ its bid 6).
    r = online_second_price({"A": 10, "B": 6, "C": 8}, {"A": 0.1, "B": 0.5, "C": 0.25})
    assert r.winners == ("B",)
    assert r.price_per_click == {"B": pytest.approx(4.0)}
    assert r.n_bidders == 3


def test_online_price_does_not_depend_on_winner_bid():
    probs = {"A": 0.2, "B": 0.4}
    for bid_b in [6, 10, 100]:  # B's score 2.4, 4, 40 always beats A's 1.0
        r = online_second_price({"A": 5, "B": bid_b}, probs)
        assert r.winners == ("B",) and r.price_per_click["B"] == pytest.approx(1.0 / 0.4)


def test_online_single_bidder_and_tie():
    assert online_second_price({"A": NAN, "B": 13}, {"A": NAN, "B": 0.3}).price_per_click == {
        "B": 0.0
    }
    # Scores tie at 2.0: A (10 × 0.2) and B (4 × 0.5); each would pay its own bid.
    r = online_second_price({"A": 10, "B": 4}, {"A": 0.2, "B": 0.5})
    assert r.winners == ("A", "B")
    assert r.price_per_click == {"A": pytest.approx(10), "B": pytest.approx(4)}


def test_run_online_hand_computed():
    bids = _wide([(10, 6, 8), (NAN, 13, NAN), (10, 4, NAN)])
    probs = _wide([(0.1, 0.5, 0.25), (NAN, 0.3, NAN), (0.2, 0.5, NAN)])
    out = run_online_auctions(bids, probs)
    assert out["price"].tolist() == pytest.approx([4.0, 0.0, 0.5 * 10 + 0.5 * 4])
    assert out["win_B"].tolist() == pytest.approx([1, 1, 0.5])
    assert out["n_tied"].tolist() == [1, 1, 2]
    assert out["expected_revenue"].tolist() == pytest.approx([2.0, 0.0, 2.0])
    assert out["winner_prob"].tolist() == pytest.approx([0.5, 0.3, 0.35])


def test_run_online_with_unit_probs_equals_part1():
    rng = np.random.default_rng(7)
    b = rng.integers(1, 15, size=(300, 3)).astype(float)
    b[rng.random(b.shape) < 0.3] = NAN
    b = b[~np.isnan(b).all(axis=1)]
    bids = _wide([tuple(r) for r in b])
    ones = bids.notna().astype(float).where(bids.notna())
    online, part1 = run_online_auctions(bids, ones), run_auctions(bids)
    assert np.allclose(online["price"], part1["price"])
    for c in ["win_A", "win_B", "win_C"]:
        assert np.allclose(online[c], part1[c])


def test_online_score_reserve():
    probs = {"A": 0.2, "B": 0.5}
    # Scores A 2.0, B 3.0. r = 1: no effect (B pays 2.0 / 0.5 = 4). r = 2.5: B pays 2.5 / 0.5 = 5.
    assert online_second_price({"A": 10, "B": 6}, probs, reserve=1).price_per_click == {
        "B": pytest.approx(4.0)
    }
    assert online_second_price({"A": 10, "B": 6}, probs, reserve=2.5).price_per_click == {
        "B": pytest.approx(5.0)
    }
    # r = 3 equals B's score: still sold, B pays its whole bid. r = 3.5: unsold.
    assert online_second_price({"A": 10, "B": 6}, probs, reserve=3).price_per_click == {
        "B": pytest.approx(6.0)
    }
    assert online_second_price({"A": 10, "B": 6}, probs, reserve=3.5).winners == ()
    # A single bidder pays the reserve per unit of score: r / p.
    assert online_second_price({"B": 6}, probs, reserve=1.5).price_per_click == {
        "B": pytest.approx(3.0)
    }


def test_run_online_reserve_keeps_winner_or_unsells():
    bids = _wide([(10, 6, 8), (NAN, 13, NAN), (1, 2, NAN)])
    probs = _wide([(0.1, 0.5, 0.25), (NAN, 0.3, NAN), (0.2, 0.5, NAN)])
    base, r = run_online_auctions(bids, probs), run_online_auctions(bids, probs, reserve=2.5)
    assert r["sold"].tolist() == [True, True, False]
    assert r["price"].tolist() == pytest.approx([2.5 / 0.5, 2.5 / 0.3, 0.0])
    assert r["expected_revenue"].tolist() == pytest.approx([2.5, 2.5, 0.0])
    sold = r["sold"]  # where sold, the winner is the same as without the reserve
    for c in ["win_A", "win_B", "win_C"]:
        assert np.allclose(r.loc[sold, c], base.loc[sold, c])


@pytest.mark.parametrize("reserve", [0.0, 1.0, 3.0])
def test_run_online_matches_scalar_on_random_auctions(reserve):
    rng = np.random.default_rng(3)
    b = rng.integers(1, 30, size=(500, 3)).astype(float)
    b[rng.random(b.shape) < 0.3] = NAN
    b = b[~np.isnan(b).all(axis=1)]
    p = np.where(np.isnan(b), NAN, rng.uniform(0.05, 0.6, size=b.shape))
    bids, probs = _wide([tuple(r) for r in b]), _wide([tuple(r) for r in p])
    out = run_online_auctions(bids, probs, reserve=reserve)
    for i in bids.index:
        ref = online_second_price(bids.loc[i].to_dict(), probs.loc[i].to_dict(), reserve=reserve)
        assert tuple(c for c in "ABC" if out.loc[i, f"win_{c}"] > 0) == ref.winners
        expected = np.mean(list(ref.price_per_click.values())) if ref.winners else 0.0
        assert out.loc[i, "price"] == pytest.approx(expected)
        assert out.loc[i, "price"] <= bids.loc[i].max()


def test_run_online_rejects_bad_inputs():
    bids = _wide([(10, 6, NAN)])
    with pytest.raises(ValueError):  # prob missing where a bid exists
        run_online_auctions(bids, _wide([(0.1, NAN, NAN)]))
    with pytest.raises(ValueError):  # prob outside (0, 1]
        run_online_auctions(bids, _wide([(0.1, 1.5, NAN)]))
