"""A small disk cache for slow, deterministic computations in the notebooks.

A result is stored under ``data/processed/cache/<name>-<key>.pkl``. The key hashes the given
parameters (seeds, repeats, ...), the input data, and the source code of the modules the
computation depends on, so a change in any of them triggers a recomputation. Deleting the
folder, or ``recompute=True``, always recomputes: a notebook run from scratch gives the same
results, only slower.
"""

import hashlib
import inspect
import json
import pickle
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from seznam_mlr.paths import DATA_PROCESSED

CACHE_DIR = DATA_PROCESSED / "cache"


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash of a data frame (values, index and column names)."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    h.update(",".join(map(str, df.columns)).encode())
    return h.hexdigest()[:16]


def cache_key(params: dict, data: list[pd.DataFrame], modules: list[ModuleType]) -> str:
    h = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode())
    for df in data:
        h.update(fingerprint(df).encode())
    for mod in modules:
        h.update(inspect.getsource(mod).encode())
    return h.hexdigest()[:16]


def cached(
    name: str,
    compute: Callable[[], Any],
    params: dict,
    data: list[pd.DataFrame],
    modules: list[ModuleType],
    recompute: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> Any:
    """Return ``compute()``, loading it from disk when the same inputs were computed before."""
    path = cache_dir / f"{name}-{cache_key(params, data, modules)}.pkl"
    if path.exists() and not recompute:
        with path.open("rb") as f:
            return pickle.load(f)
    result = compute()
    cache_dir.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(result, f)
    return result
