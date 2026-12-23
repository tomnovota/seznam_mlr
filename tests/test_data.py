"""Tests for seznam_mlr.data on tiny hand-made inputs."""

import numpy as np
import pandas as pd
import pytest

from seznam_mlr.data import bids_to_long, join_bids_features, load_bids, load_features

T0 = pd.Timestamp("2022-01-01 00:00:00")
T1 = pd.Timestamp("2022-01-01 00:01:18")


def _wide() -> pd.DataFrame:
    # auction 0: all three bid; auction 1: only B (single bidder), A and C missing
    return pd.DataFrame(
        {
            "time": [T0, T1],
            "auction_id": [0, 1],
            "A": [10.0, np.nan],
            "B": [5.0, 7.0],
            "C": [10.0, np.nan],
        }
    )


def _features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "auction_id": [0, 0, 0, 1],
            "bidder_id": ["A", "B", "C", "B"],
            "time": [T0, T0, T0, T1],
            "feature_1": [1.0, 2.0, 1.5, 2.0],
            "feature_2": [2.0, 2.0, 2.0, 2.1],
            "prob": [0.2, 0.4, 0.3, 0.5],
            "click": [0, 1, 0, 0],
        }
    )


def test_bids_to_long_drops_missing_and_keeps_values():
    long = bids_to_long(_wide())
    assert len(long) == 4  # 3 + 1 bidders
    assert list(long.columns) == ["auction_id", "time", "bidder_id", "bid"]
    assert long.loc[long.auction_id == 1, "bidder_id"].tolist() == ["B"]
    assert long.loc[(long.auction_id == 0) & (long.bidder_id == "C"), "bid"].item() == 10.0


def test_join_ok():
    joined = join_bids_features(bids_to_long(_wide()), _features())
    assert len(joined) == 4
    assert joined.loc[(joined.auction_id == 0) & (joined.bidder_id == "B"), "click"].item() == 1
    assert "time" in joined and "time_bids" not in joined


def test_join_raises_on_features_row_without_bid():
    feats = pd.concat([_features(), _features().iloc[[0]].assign(auction_id=1)])
    with pytest.raises(ValueError, match="unmatched"):
        join_bids_features(bids_to_long(_wide()), feats)


def test_join_raises_on_bid_without_features_row():
    with pytest.raises(ValueError, match="unmatched"):
        join_bids_features(bids_to_long(_wide()), _features().iloc[:3])


def test_join_raises_on_time_mismatch():
    feats = _features()
    feats.loc[3, "time"] = T0
    with pytest.raises(ValueError, match="time"):
        join_bids_features(bids_to_long(_wide()), feats)


def test_load_bids_rejects_duplicated_auction(tmp_path):
    wide = pd.concat([_wide(), _wide().iloc[[0]]])
    wide.to_csv(tmp_path / "bids_train.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        load_bids("train", data_dir=tmp_path)


def test_load_features_converts_click_and_rejects_bad_prob(tmp_path):
    _features().to_csv(tmp_path / "features_train.csv", index=False)
    assert load_features("train", data_dir=tmp_path)["click"].dtype.kind == "i"
    _features().assign(prob=1.5).to_csv(tmp_path / "features_train.csv", index=False)
    with pytest.raises(ValueError, match="prob"):
        load_features("train", data_dir=tmp_path)


def test_unknown_split_rejected():
    with pytest.raises(ValueError, match="split"):
        load_bids("valid")
