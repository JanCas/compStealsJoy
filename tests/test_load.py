import json
import base64
import shutil

import numpy as np
import pandas as pd
import pytest

from compStealsJoy import create_split, load_split
from compStealsJoy._format import checksum, fingerprint, json_bytes, write_json


def rewrite(path, mutate_manifest=None, mutate_split=None):
    manifest = json.loads((path / "dataset.json").read_text())
    split = json.loads((path / "split.json").read_text())
    if mutate_manifest:
        mutate_manifest(manifest)
    if mutate_split:
        mutate_split(split)
    manifest["split_sha256"] = checksum(json_bytes(split))
    manifest["fingerprint"] = fingerprint(manifest, split)
    write_json(path / "dataset.json", manifest)
    write_json(path / "split.json", split)


def test_load_is_aligned_ordered_and_independent(table, settings, tmp_path):
    path = create_split(table, tmp_path / "v1", **settings)
    saved = json.loads((path / "split.json").read_text())
    first, second = load_split(path), load_split(path)
    indexed = table.set_index("sample_id")
    for name in ("train", "validation", "test"):
        subset = getattr(first, name)
        ids = saved["ids"][name]
        assert subset.ids.tolist() == ids
        pd.testing.assert_frame_equal(subset.X, indexed.loc[ids, settings["feature_columns"]])
        pd.testing.assert_series_equal(subset.y, indexed.loc[ids, "outcome"])
    assert first.dataset_name == "measurements"
    assert first.dataset_version == "v1"
    assert first.fingerprint == second.fingerprint
    first.train.X.iloc[0, 0] = -1
    pd.testing.assert_frame_equal(load_split(path).train.X, second.train.X)
    moved = tmp_path / "renamed"
    shutil.move(path, moved)
    assert load_split(moved).fingerprint == second.fingerprint
    assert load_split(moved).dataset_version == "v1"


@pytest.mark.parametrize("artifact", ["data.parquet", "split.json", "dataset.json"])
def test_detects_changes(table, settings, tmp_path, artifact):
    path = create_split(table, tmp_path / "v1", **settings)
    if artifact == "data.parquet":
        with (path / artifact).open("ab") as stream:
            stream.write(b"changed")
    else:
        value = json.loads((path / artifact).read_text())
        if artifact == "split.json":
            value["ids"]["train"].reverse()
        else:
            value["target_column"] = "pressure"
        write_json(path / artifact, value)
    with pytest.raises(ValueError, match="checksum|fingerprint"):
        load_split(path)


@pytest.mark.parametrize("case", ["duplicate", "overlap", "unknown", "omission", "count", "id_type"])
def test_rejects_invalid_membership_even_with_refreshed_checksums(table, settings, tmp_path, case):
    path = create_split(table, tmp_path / "v1", **settings)

    def mutate(split):
        ids = split["ids"]
        if case == "duplicate":
            ids["train"][0] = ids["train"][1]
        elif case == "overlap":
            ids["train"][0] = ids["test"][0]
        elif case == "unknown":
            ids["train"][0] = "unknown"
        elif case == "omission":
            ids["train"].pop()
            split["counts"]["train"] -= 1
        elif case == "count":
            split["counts"]["train"] += 1
        else:
            ids["train"][0] = 100

    rewrite(path, mutate_split=mutate)
    with pytest.raises(ValueError):
        load_split(path)


@pytest.mark.parametrize("key,value", [
    ("format_version", 999), ("format_version", True),
    ("row_count", 999), ("schema", []), ("schema", [None]),
    ("feature_columns", "pressure"), ("feature_columns", ["outcome"]),
    ("dataset_version", ""), ("data_sha256", "invalid"),
])
def test_rejects_invalid_manifest(table, settings, tmp_path, key, value):
    path = create_split(table, tmp_path / "v1", **settings)
    rewrite(path, mutate_manifest=lambda manifest: manifest.update({key: value}))
    with pytest.raises(ValueError):
        load_split(path)


@pytest.mark.parametrize("filename", ["dataset.json", "split.json", "data.parquet"])
def test_rejects_incomplete_bundle(table, settings, tmp_path, filename):
    path = create_split(table, tmp_path / "v1", **settings)
    (path / filename).unlink()
    with pytest.raises(ValueError):
        load_split(path)


def test_round_trip_supported_dtypes_and_missing_features(settings, tmp_path):
    table = pd.DataFrame({
        "sample_id": pd.Series([f"id-{i}" for i in range(12)], dtype="string"),
        "temperature": pd.Series([1, None, 3] * 4, dtype="Float64"),
        "pressure": pd.Series([1, None, 3] * 4, dtype="Int64"),
        "enabled": pd.Series([True, None, False] * 4, dtype="boolean"),
        "kind": pd.Categorical(["a", "b", None] * 4, categories=["b", "a", "unused"], ordered=True),
        "text": pd.Series(["x", None, "y"] * 4, dtype="string"),
        "outcome": pd.Categorical(["yes", "no"] * 6),
    })
    settings = {**settings, "feature_columns": ["kind", "enabled", "text", "pressure", "temperature"]}
    path = create_split(table, tmp_path / "v1", **settings, stratify=True)
    split = load_split(path)
    indexed = table.set_index("sample_id")
    for name in ("train", "validation", "test"):
        subset = getattr(split, name)
        pd.testing.assert_frame_equal(subset.X, indexed.loc[subset.ids, settings["feature_columns"]])
        pd.testing.assert_series_equal(subset.y, indexed.loc[subset.ids, "outcome"])


def test_empty_stratified_dataset_is_rejected(table, settings, tmp_path):
    with pytest.raises(ValueError, match="at least 3"):
        create_split(table.iloc[:0], tmp_path / "v1", **settings, stratify=True)


@pytest.mark.parametrize("role", ["feature", "target"])
@pytest.mark.parametrize("categories", [
    pd.Index([2, 1, 3], dtype="int64"),
    pd.Index([2**63 + 1, 2**63 + 3, 2**63 + 5], dtype="uint64"),
    pd.Index([2.5, 1.5, 3.5], dtype="float32"),
    pd.Index([float("inf"), float("-inf"), 1.0], dtype="float64"),
    pd.Index([True, False], dtype="bool"),
    pd.Index([2, 1, 3], dtype=object),
    pd.Index([2, 1, 3], name="levels"),
])
def test_numeric_categories_preserve_values_order_and_unused_levels(
    settings, tmp_path, role, categories,
):
    codes = [0, 1, -1] * 4 if role == "feature" else [0, 1] * 6
    values = pd.Categorical.from_codes(codes, categories=categories, ordered=True)
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(12)],
        "temperature": values if role == "feature" else np.arange(12),
        "pressure": np.arange(12),
        "outcome": values if role == "target" else [0, 1] * 6,
    })
    path = create_split(table, tmp_path / "v1", **settings, stratify=True)
    split = load_split(path)
    indexed = table.set_index("sample_id")
    for name in ("train", "validation", "test"):
        subset = getattr(split, name)
        pd.testing.assert_frame_equal(subset.X, indexed.loc[subset.ids, settings["feature_columns"]])
        pd.testing.assert_series_equal(subset.y, indexed.loc[subset.ids, "outcome"])


def test_empty_numeric_categories_are_preserved(settings, tmp_path):
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(6)],
        "temperature": pd.Categorical.from_codes([-1] * 6, categories=pd.Index([], dtype="int64")),
        "pressure": range(6), "outcome": [0, 1] * 3,
    })
    split = load_split(create_split(table, tmp_path / "v1", **settings))
    for name in ("train", "validation", "test"):
        subset = getattr(split, name)
        expected = table.set_index("sample_id").loc[subset.ids, "temperature"]
        pd.testing.assert_series_equal(subset.X.temperature, expected)


def test_legacy_version_one_bundle_still_loads(table, settings, tmp_path):
    path = create_split(table, tmp_path / "v1", **settings)

    def legacy(manifest):
        manifest["format_version"] = 1
        manifest.pop("categoricals")

    rewrite(path, mutate_manifest=legacy)
    loaded = load_split(path)
    assert len(loaded.train.X) + len(loaded.validation.X) + len(loaded.test.X) == len(table)


@pytest.mark.parametrize("case", ["base64", "arrow", "unknown_column", "ordered"])
def test_invalid_category_definitions_are_rejected(table, settings, tmp_path, case):
    table = table.copy()
    table["temperature"] = pd.Categorical([1, 2] * 20, ordered=True)
    path = create_split(table, tmp_path / "v1", **settings)

    def mutate(manifest):
        definition = manifest["categoricals"]["temperature"]
        if case == "base64":
            definition["categories_arrow"] = "!not-base64!"
        elif case == "arrow":
            definition["categories_arrow"] = base64.b64encode(b"not-arrow").decode("ascii")
        elif case == "unknown_column":
            manifest["categoricals"]["unknown"] = definition
        else:
            definition["ordered"] = "yes"

    rewrite(path, mutate_manifest=mutate)
    with pytest.raises(ValueError, match="categor"):
        load_split(path)


def test_category_definitions_are_fingerprinted(table, settings, tmp_path):
    table = table.copy()
    table["temperature"] = pd.Categorical([1, 2] * 20, ordered=True)
    path = create_split(table, tmp_path / "v1", **settings)
    manifest = json.loads((path / "dataset.json").read_text())
    manifest["categoricals"]["temperature"]["ordered"] = False
    write_json(path / "dataset.json", manifest)
    with pytest.raises(ValueError, match="fingerprint"):
        load_split(path)


@pytest.mark.parametrize("dtype", ["int32[pyarrow]", "uint64[pyarrow]", "float32[pyarrow]", "bool[pyarrow]"])
def test_supported_arrow_numeric_types_remain_loadable(settings, tmp_path, dtype):
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(12)],
        "temperature": pd.Series([1, None, 0] * 4, dtype=dtype),
        "pressure": range(12), "outcome": [0, 1] * 6,
    })
    split = load_split(create_split(table, tmp_path / "v1", **settings))
    indexed = table.set_index("sample_id")
    for name in ("train", "validation", "test"):
        subset = getattr(split, name)
        pd.testing.assert_frame_equal(subset.X, indexed.loc[subset.ids, settings["feature_columns"]])
