"""Second-price (Vickrey) auction mechanics, written once and tested.

Rules (assignment, Part 1): the highest bid wins and pays the second-highest bid. Decisions taken
for the edge cases (see docs/review_log.md):

- A missing bid (NaN) means the bidder didn't take part (R4).
- Single bidder: no second bid, so the price is 0, or the reserve if one is set (R4).
- Tie at the top: every tied bidder is a winner with a 1/k share of the win, and the price equals
  the tied bid, whoever wins (R7). ``random_tiebreak`` gives the one-winner-per-auction check.
- Optional reserve price r (what-if, R4): bids below r lose; if the top bid is below r, the slot is
  unsold (revenue 0); otherwise the winner pays max(second bid, r). r = 0 reproduces the rules as
  written.

``second_price`` is a plain reference implementation for one auction. ``run_auctions`` is the
vectorised version used on the data. The tests check that the two agree.

Online auctions (assignment, Part 2): bidders are ranked by the **score** = bid × click
probability (the "online bid"). The winner pays only on a click, and the price per click is
p.p.₂ / p.p.₁ × bid₂ = score₂ / p.p.₁ (the second-ranked score divided by the winner's own click
probability). This never exceeds the winner's bid and doesn't depend on it. Edge cases mirror
Part 1 (R14): single bidder → price 0; a tie in the score → each tied bidder wins a 1/k share and
would pay score₂ / own p.p. = its own bid. An optional reserve is a floor on the score
(what-if, R14). ``online_second_price`` is the scalar reference,
``run_online_auctions`` the vectorised version.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seznam_mlr.data import BIDDERS


@dataclass(frozen=True)
class AuctionResult:
    winners: tuple[str, ...]  # all bidders tied at the top bid; empty if unsold
    price: float  # what the winner pays; 0 if unsold
    n_bidders: int  # bidders who took part (non-missing bid)
    sold: bool


def second_price(bids: Mapping[str, float], reserve: float = 0.0) -> AuctionResult:
    """Run one second-price auction. ``bids`` maps bidder -> bid; NaN or None = didn't take part."""
    present = {k: float(v) for k, v in bids.items() if v is not None and not np.isnan(v)}
    if not present:
        raise ValueError("auction with no bids")
    ranked = sorted(present.values(), reverse=True)
    top = ranked[0]
    if top < reserve:
        return AuctionResult(winners=(), price=0.0, n_bidders=len(present), sold=False)
    second = ranked[1] if len(ranked) > 1 else 0.0
    winners = tuple(sorted(k for k, v in present.items() if v == top))
    return AuctionResult(
        winners=winners, price=max(second, reserve), n_bidders=len(present), sold=True
    )


def run_auctions(
    bids: pd.DataFrame, bidders: Sequence[str] = BIDDERS, reserve: float = 0.0
) -> pd.DataFrame:
    """Run every auction of a wide bids table (one row per auction, one column per bidder).

    Returns a frame with the same index and columns: ``top_bid``, ``second_bid`` (NaN for a single
    bidder), ``price``, ``n_bidders``, ``n_tied`` (bidders at the top bid), ``sold`` and
    ``win_<bidder>`` (the bidder's share of the win: 1, 1/k under a k-way tie, or 0).
    """
    b = bids[list(bidders)].to_numpy(dtype=float)
    n_bidders = np.sum(~np.isnan(b), axis=1)
    if (n_bidders == 0).any():
        raise ValueError("auction with no bids")

    ranked = np.sort(np.where(np.isnan(b), -np.inf, b), axis=1)  # ascending, absent = -inf
    top = ranked[:, -1]
    second = np.where(n_bidders >= 2, ranked[:, -2], np.nan)

    sold = top >= reserve
    price = np.where(sold, np.maximum(np.nan_to_num(second, nan=0.0), reserve), 0.0)

    is_top = b == top[:, None]  # NaN compares False, so absent bidders are never winners
    n_tied = is_top.sum(axis=1)
    shares = np.where(sold[:, None], is_top / n_tied[:, None], 0.0)

    out = pd.DataFrame(
        {
            "top_bid": top,
            "second_bid": second,
            "price": price,
            "n_bidders": n_bidders,
            "n_tied": n_tied,
            "sold": sold,
        },
        index=bids.index,
    )
    for i, name in enumerate(bidders):
        out[f"win_{name}"] = shares[:, i]

    # Invariants: a sold auction's price never exceeds the winning bid; shares sum to 1 if sold.
    assert (out.loc[sold, "price"] <= out.loc[sold, "top_bid"]).all()
    assert np.allclose(shares.sum(axis=1), sold.astype(float))
    return out


def random_tiebreak(
    results: pd.DataFrame, bidders: Sequence[str] = BIDDERS, seed: int = 0
) -> pd.Series:
    """Pick one winner per auction, uniformly among the tied bidders (``run_auctions`` output).

    Returns the winner's name per auction, or None if the auction was unsold.
    """
    rng = np.random.default_rng(seed)
    shares = results[[f"win_{b}" for b in bidders]].to_numpy()
    names = np.asarray(bidders, dtype=object)
    winners = [rng.choice(names[row > 0]) if row.sum() > 0 else None for row in shares]
    return pd.Series(winners, index=results.index, name="winner")


@dataclass(frozen=True)
class OnlineResult:
    winners: tuple[str, ...]  # all bidders tied at the top score
    price_per_click: dict[str, float]  # what each winner pays if its ad is clicked
    n_bidders: int


def online_second_price(
    bids: Mapping[str, float], probs: Mapping[str, float], reserve: float = 0.0
) -> OnlineResult:
    """Run one online auction. ``bids`` and ``probs`` map bidder -> value; NaN/None = absent.

    ``reserve`` is a floor on the score (bid × prob): if the top score is below it, the slot is
    unsold (no winners); otherwise each winner pays max(second score, reserve) / own prob per click.
    """
    present = {k: float(v) for k, v in bids.items() if v is not None and not np.isnan(v)}
    if not present:
        raise ValueError("auction with no bids")
    p = {k: float(probs[k]) for k in present}
    if not all(0 < v <= 1 for v in p.values()):
        raise ValueError("click probabilities of participants must be in (0, 1]")
    score = {k: present[k] * p[k] for k in present}
    ranked = sorted(score.values(), reverse=True)
    if ranked[0] < reserve:
        return OnlineResult(winners=(), price_per_click={}, n_bidders=len(present))
    second = max(ranked[1] if len(ranked) > 1 else 0.0, reserve)
    winners = tuple(sorted(k for k, v in score.items() if v == ranked[0]))
    return OnlineResult(
        winners=winners,
        price_per_click={k: second / p[k] for k in winners},
        n_bidders=len(present),
    )


def run_online_auctions(
    bids: pd.DataFrame,
    probs: pd.DataFrame,
    bidders: Sequence[str] = BIDDERS,
    reserve: float = 0.0,
) -> pd.DataFrame:
    """Run every online auction. ``bids`` and ``probs`` are wide tables with the same index and a
    column per bidder; a prob must be present exactly where the bid is.

    Ranking, ties and the optional ``reserve`` (a floor on the score bid × prob) reuse
    ``run_auctions`` on the scores: its price, in score units, is max(second score, reserve), and
    the price per click is that divided by the winner's prob. A score reserve never changes *which*
    ad wins; it only raises the price or leaves the slot unsold.

    Returns per auction: ``top_score``, ``second_score`` (NaN for a single bidder), ``n_bidders``,
    ``n_tied``, ``sold``, ``win_<bidder>`` (1, 1/k under a k-way tie, or 0), ``price`` (price per
    click; under a tie the share-weighted mean over the tied winners; 0 if unsold),
    ``winner_prob`` (share-weighted) and ``expected_revenue`` = Σ share × price × prob, which
    equals max(second score, reserve) if sold, else 0.
    """
    cols = list(bidders)
    if not bids.index.equals(probs.index):
        raise ValueError("bids and probs must have the same index")
    b = bids[cols].to_numpy(dtype=float)
    p = probs[cols].to_numpy(dtype=float)
    if not np.array_equal(np.isnan(b), np.isnan(p)):
        raise ValueError("prob must be present exactly where the bid is")
    if not ((p[~np.isnan(p)] > 0) & (p[~np.isnan(p)] <= 1)).all():
        raise ValueError("click probabilities must be in (0, 1]")

    ranked = run_auctions(
        pd.DataFrame(b * p, index=bids.index, columns=cols), cols, reserve=reserve
    )
    shares = ranked[[f"win_{c}" for c in cols]].to_numpy()
    score_price = ranked["price"].to_numpy()  # max(second score, reserve) if sold, else 0
    with np.errstate(invalid="ignore", divide="ignore"):
        price_each = np.where(shares > 0, score_price[:, None] / p, 0.0)

    out = pd.DataFrame(
        {
            "top_score": ranked["top_bid"],
            "second_score": ranked["second_bid"],
            "n_bidders": ranked["n_bidders"],
            "n_tied": ranked["n_tied"],
            "sold": ranked["sold"],
        },
        index=bids.index,
    )
    for i, name in enumerate(cols):
        out[f"win_{name}"] = shares[:, i]
    out["price"] = (shares * price_each).sum(axis=1)
    out["winner_prob"] = np.nansum(shares * np.nan_to_num(p), axis=1)
    out["expected_revenue"] = (shares * price_each * np.nan_to_num(p)).sum(axis=1)

    # Invariants: a winner never pays more than its bid per click; expected revenue = score price.
    winner_bid = np.where(shares > 0, np.nan_to_num(b), np.inf)
    assert (price_each <= winner_bid + 1e-9)[shares > 0].all()
    assert np.allclose(out["expected_revenue"], score_price)
    return out


def run_online_auctions_long(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    """``run_online_auctions`` on a long table (one row per auction × bidder, columns
    auction_id, bidder_id, bid and ``prob_col``); one result row per auction_id."""
    wide_b = df.pivot(index="auction_id", columns="bidder_id", values="bid")
    wide_p = df.pivot(index="auction_id", columns="bidder_id", values=prob_col)
    cols = [b for b in BIDDERS if b in wide_b.columns]
    return run_online_auctions(wide_b.reindex(columns=cols), wide_p.reindex(columns=cols), cols)


def win_shares_long(df: pd.DataFrame, res: pd.DataFrame) -> np.ndarray:
    """Each row's share of the win in ``res`` (from ``run_online_auctions_long``), aligned with
    the rows of ``df``: 1 for the sole winner, 1/k under a k-way tie, 0 otherwise."""
    cols = [c for c in res.columns if c.startswith("win_")]
    shares = res[cols].set_axis([c[4:] for c in cols], axis=1).stack()
    return df.set_index(["auction_id", "bidder_id"]).index.map(shares).to_numpy(dtype=float)
