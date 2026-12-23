"""Loading, reshaping and joining the assignment data, with the validity checks in one place.

The functions only parse, reshape and validate. They don't make modelling decisions: no tie-breaks,
no rescaling, no imputation. Every check raises ``ValueError`` with a message, so a notebook that
runs top to bottom has passed all of them.
"""

from pathlib import Path

import pandas as pd

from seznam_mlr.paths import DATA_RAW

BIDDERS = ("A", "B", "C")
SPLITS = ("train", "test")


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def load_bids(split: str, data_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Load ``bids_<split>.csv`` in its original wide form: one row per auction, a column per bidder.

    A missing bid (NaN) means the bidder didn't take part in that auction.
    """
    _check_split(split)
    df = pd.read_csv(data_dir / f"bids_{split}.csv", parse_dates=["time"])
    expected = ["time", "auction_id", *BIDDERS]
    if list(df.columns) != expected:
        raise ValueError(f"unexpected columns {list(df.columns)}, expected {expected}")
    if df["auction_id"].duplicated().any():
        raise ValueError("duplicated auction_id in bids")
    bids = df[list(BIDDERS)]
    if (bids <= 0).any().any():
        raise ValueError("non-positive bid found")
    if bids.isna().all(axis=1).any():
        raise ValueError("auction with no bid at all")
    return df


def load_features(split: str, data_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Load ``features_<split>.csv``: one row per (auction, bidder) that took part.

    ``click`` is converted to int after checking that it only holds 0 and 1.
    """
    _check_split(split)
    df = pd.read_csv(data_dir / f"features_{split}.csv", parse_dates=["time"])
    if df.duplicated(["auction_id", "bidder_id"]).any():
        raise ValueError("duplicated (auction_id, bidder_id) in features")
    if not df["bidder_id"].isin(BIDDERS).all():
        raise ValueError(f"unknown bidder_id: {set(df['bidder_id']) - set(BIDDERS)}")
    if df.isna().any().any():
        raise ValueError("missing values in features")
    if not df["click"].isin([0, 1]).all():
        raise ValueError("click must be 0 or 1")
    df["click"] = df["click"].astype(int)
    if "prob" in df and not df["prob"].between(0, 1).all():
        raise ValueError("prob outside [0, 1]")
    return df


def bids_to_long(bids: pd.DataFrame) -> pd.DataFrame:
    """Reshape wide bids into one row per (auction, bidder) that took part (missing bids dropped)."""
    long = bids.melt(
        id_vars=["auction_id", "time"],
        value_vars=list(BIDDERS),
        var_name="bidder_id",
        value_name="bid",
    ).dropna(subset=["bid"])
    expected_rows = int(bids[list(BIDDERS)].notna().sum().sum())
    if len(long) != expected_rows:
        raise ValueError(f"long form has {len(long)} rows, expected {expected_rows}")
    return long.sort_values(["auction_id", "bidder_id"]).reset_index(drop=True)


def join_bids_features(bids_long: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Join long bids with features 1:1 on (auction_id, bidder_id).

    Raises if any bid lacks a features row or vice versa, or if the two files disagree on the
    auction time. Returns one row per (auction, bidder) with the bid and all feature columns.
    """
    merged = bids_long.merge(
        features,
        on=["auction_id", "bidder_id"],
        how="outer",
        validate="one_to_one",
        suffixes=("_bids", "_features"),
        indicator=True,
    )
    unmatched = merged["_merge"].value_counts().drop("both", errors="ignore")
    if unmatched.sum() > 0:
        raise ValueError(f"unmatched rows in join: {unmatched[unmatched > 0].to_dict()}")
    if (merged["time_bids"] != merged["time_features"]).any():
        raise ValueError("bids and features disagree on auction time")
    merged = merged.drop(columns=["_merge", "time_features"]).rename(columns={"time_bids": "time"})
    return merged.sort_values(["auction_id", "bidder_id"]).reset_index(drop=True)
