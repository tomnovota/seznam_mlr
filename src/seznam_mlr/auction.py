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
