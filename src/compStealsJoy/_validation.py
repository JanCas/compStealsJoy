"""Input contracts shared by creation and verified loading."""

import math
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from ._format import SUBSETS


def nonempty_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def validate_settings(fractions: dict, seed: int, stratify: bool) -> np.ndarray:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(stratify) is not bool:
        raise ValueError("stratify must be a Boolean")
    if not isinstance(fractions, dict) or set(fractions) != set(SUBSETS):
        raise ValueError("fractions must specify train, validation, and test")
    values = list(fractions[name] for name in SUBSETS)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
           or v <= 0 for v in values):
        raise ValueError("fractions must be finite, positive numbers")
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("fractions must sum to one")
    return np.asarray(values, dtype=float) / total


def validate_frame(data: pd.DataFrame, id_column: str, target_column: str,
                   feature_columns: list[str]) -> None:
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame")
    if len(data) < 3:
        raise ValueError(f"Need at least 3 samples to populate all subsets; got {len(data)}")
    if not data.columns.is_unique or not all(isinstance(c, str) for c in data.columns):
        raise ValueError("data must have unique string column names")
    nonempty_string(id_column, "id_column")
    nonempty_string(target_column, "target_column")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("feature_columns must be a nonempty list of column names")
    if not all(isinstance(c, str) for c in feature_columns):
        raise ValueError("feature_columns must contain string column names")
    roles = [id_column, target_column, *feature_columns]
    if len(set(roles)) != len(roles):
        raise ValueError("ID, target, and feature columns must all be distinct")
    missing = set(roles) - set(data.columns)
    if missing:
        raise ValueError(f"Columns not found: {sorted(missing)}")
    ids = data[id_column]
    if not ids.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("Sample IDs must be nonempty strings without nulls")
    if not ids.is_unique:
        raise ValueError("Sample IDs must be unique")
    if data[target_column].isna().any():
        raise ValueError("Target values must not be missing")
    for name in data.columns:
        series = data[name]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            kind = ptypes.infer_dtype(series.cat.categories, skipna=True)
            supported = kind in {"string", "unicode", "integer", "floating",
                                 "mixed-integer-float", "boolean", "empty"}
        elif ptypes.is_object_dtype(dtype):
            supported = ptypes.infer_dtype(series, skipna=True) in {"string", "empty"}
        else:
            supported = (ptypes.is_bool_dtype(dtype) or ptypes.is_string_dtype(dtype)
                         or (ptypes.is_numeric_dtype(dtype)
                             and dtype.kind in "iuf"))
        if not supported:
            raise ValueError(f"Unsupported dtype or values in column {name!r}: {dtype}")
