"""Create one immutable dataset-and-split bundle."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ._categoricals import encode_categories
from ._format import (
    ALGORITHM_VERSION, FORMAT_VERSION, SUBSETS, checksum, fingerprint,
    json_bytes, parquet_schema, write_json,
)
from ._validation import nonempty_string, validate_frame, validate_settings


def _allocate(count: int, fractions: np.ndarray) -> np.ndarray:
    """Round quotas with a one-sample minimum; ties follow SUBSETS order."""
    if count < 3:
        raise ValueError(f"Need at least 3 samples to populate all subsets; got {count}")
    quotas = count * fractions
    sizes = np.maximum(1, np.floor(quotas).astype(int))
    while sizes.sum() < count:
        sizes[np.argmax(quotas - sizes)] += 1
    while sizes.sum() > count:
        excess = np.where(sizes > 1, sizes - quotas, -np.inf)
        sizes[np.argmax(excess)] -= 1
    return sizes


def _membership(data: pd.DataFrame, id_column: str, target_column: str,
                fractions: np.ndarray, seed: int, stratify: bool) -> dict:
    rng = np.random.Generator(np.random.PCG64(seed))
    if stratify:
        codes, labels = pd.factorize(data[target_column], sort=False)
        counts = np.bincount(codes, minlength=len(labels))
        if np.any(counts < 3):
            rare = {}
            for label, count in zip(labels, counts):
                if count < 3:
                    rare[str(label)] = int(count)
                    if len(rare) == 10:
                        break
            raise ValueError(
                f"Stratification needs at least 3 samples per class; counts (first 10): {rare}"
            )
        # Stable sorting retains the original row order within each class, so
        # random-v1 keeps precisely the same seeded assignments as before.
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.cumsum(counts)[:-1])
    else:
        groups = [np.arange(len(data))]
    positions = {name: [] for name in SUBSETS}
    for group in groups:
        shuffled = rng.permutation(group)
        sizes = _allocate(len(group), fractions)
        for name, chunk in zip(SUBSETS, np.split(shuffled, np.cumsum(sizes)[:-1])):
            positions[name].extend(chunk.tolist())
    return {
        name: data[id_column].iloc[rng.permutation(positions[name])].tolist()
        for name in SUBSETS
    }


def _publish(staging: Path, destination: Path) -> None:
    # Exclusive reservation prevents concurrent creators from replacing a bundle.
    destination.mkdir()
    published = []
    try:
        # The manifest is the commit marker and must be published last.
        for name in ("data.parquet", "split.json", "dataset.json"):
            os.link(staging / name, destination / name)
            published.append(destination / name)
    except BaseException:
        for path in reversed(published):
            path.unlink()
        destination.rmdir()
        raise


def create_split(
    data: pd.DataFrame,
    destination: str | Path,
    *,
    dataset_name: str,
    dataset_version: str,
    id_column: str,
    target_column: str,
    feature_columns: list[str],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    stratify: bool = False,
) -> Path:
    """Save a snapshot and ordered split; never replace an existing destination.

    IDs must be unique nonempty strings. Proportions are approximate, with at
    least one sample in every subset (per class when stratifying). Repeatability
    requires the same ordered input, settings, and splitting-algorithm version.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Destination already exists: {destination}")
    nonempty_string(dataset_name, "dataset_name")
    nonempty_string(dataset_version, "dataset_version")
    validate_frame(data, id_column, target_column, feature_columns)
    fractions = dict(zip(SUBSETS, (train_fraction, validation_fraction, test_fraction)))
    weights = validate_settings(fractions, seed, stratify)
    ids = _membership(data, id_column, target_column, weights, seed, stratify)
    split = {
        "algorithm_version": ALGORITHM_VERSION,
        "seed": seed,
        "stratify": stratify,
        "fractions": dict(zip(SUBSETS, weights.tolist())),
        "counts": {name: len(ids[name]) for name in SUBSETS},
        "ids": ids,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compStealsJoy-", dir=destination.parent) as temp:
        staging = Path(temp)
        data.to_parquet(staging / "data.parquet", engine="pyarrow", index=False)
        content = (staging / "data.parquet").read_bytes()
        manifest = {
            "format_version": FORMAT_VERSION,
            "dataset_name": dataset_name,
            "dataset_version": dataset_version,
            "id_column": id_column,
            "target_column": target_column,
            "feature_columns": feature_columns,
            "schema": parquet_schema(content),
            "categoricals": encode_categories(data),
            "row_count": len(data),
            "data_sha256": checksum(content),
            "split_sha256": checksum(json_bytes(split)),
        }
        manifest["fingerprint"] = fingerprint(manifest, split)
        write_json(staging / "split.json", split)
        write_json(staging / "dataset.json", manifest)
        _publish(staging, destination)
    return destination
