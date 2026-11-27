from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from compStealsJoy import create_split
from compStealsJoy import _create
from compStealsJoy._format import checksum, fingerprint, json_bytes


def test_creation_is_complete_disjoint_and_repeatable(table, settings, tmp_path):
    np.random.seed(12)
    state = np.random.get_state()
    first = create_split(table, tmp_path / "first", **settings)
    second = create_split(table, tmp_path / "second", **settings)
    split = json.loads((first / "split.json").read_text())
    manifest = json.loads((first / "dataset.json").read_text())
    members = [value for ids in split["ids"].values() for value in ids]
    assert len(members) == len(set(members)) == len(table)
    assert set(members) == set(table.sample_id)
    assert split["counts"] == {"train": 28, "validation": 6, "test": 6}
    assert (first / "split.json").read_bytes() == (second / "split.json").read_bytes()
    assert manifest["fingerprint"] == fingerprint(manifest, split)
    assert manifest["split_sha256"] == checksum(json_bytes(split))
    pd.testing.assert_frame_equal(pd.read_parquet(first / "data.parquet"), table.reset_index(drop=True))
    assert np.array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]


def test_stratification_represents_every_class(table, settings, tmp_path):
    path = create_split(table, tmp_path / "v1", **settings, stratify=True)
    split = json.loads((path / "split.json").read_text())
    by_id = table.set_index("sample_id")
    for ids in split["ids"].values():
        counts = by_id.loc[ids, "outcome"].value_counts()
        assert set(counts.index) == {0, 1}
        assert counts[0] == counts[1]


@pytest.mark.parametrize("count,expected", [(3, [1, 1, 1]), (4, [2, 1, 1]), (10, [7, 2, 1])])
def test_allocation_rounding(count, expected):
    assert _create._allocate(count, np.array([.7, .15, .15])).tolist() == expected


@pytest.mark.parametrize("changes", [
    {"seed": -1}, {"seed": True}, {"stratify": "yes"},
    {"train_fraction": float("nan")}, {"train_fraction": 0},
    {"train_fraction": .8}, {"test_fraction": True},
    {"feature_columns": ["sample_id"]}, {"feature_columns": ["pressure", "pressure"]},
    {"feature_columns": []}, {"target_column": "missing"}, {"dataset_version": ""},
])
def test_invalid_settings_leave_no_bundle(table, settings, tmp_path, changes):
    with pytest.raises(ValueError):
        create_split(table, tmp_path / "v1", **{**settings, **changes})
    assert not (tmp_path / "v1").exists()


@pytest.mark.parametrize("case", ["duplicate", "numeric", "null", "empty", "target_null", "objects"])
def test_invalid_data(table, settings, tmp_path, case):
    table = table.reset_index(drop=True)
    if case == "duplicate":
        table.loc[0, "sample_id"] = table.loc[1, "sample_id"]
    elif case == "numeric":
        table["sample_id"] = range(len(table))
    elif case == "null":
        table.loc[0, "sample_id"] = None
    elif case == "empty":
        table.loc[0, "sample_id"] = " "
    elif case == "target_null":
        table.loc[0, "outcome"] = np.nan
    else:
        table["notes"] = [[1]] * len(table)
    with pytest.raises(ValueError):
        create_split(table, tmp_path / "v1", **settings)


def test_small_dataset_and_rare_classes(table, settings, tmp_path):
    with pytest.raises(ValueError, match="at least 3 samples"):
        create_split(table.iloc[:2], tmp_path / "small", **settings)
    table = table.copy()
    table["outcome"] = [1] + [0] * 39
    with pytest.raises(ValueError, match="per class; counts"):
        create_split(table, tmp_path / "rare", **settings, stratify=True)


def test_existing_destination_is_untouched(table, settings, tmp_path):
    path = create_split(table, tmp_path / "v1", **settings)
    before = {f.name: f.read_bytes() for f in path.iterdir()}
    with pytest.raises(FileExistsError):
        create_split(table, path, **settings)
    assert before == {f.name: f.read_bytes() for f in path.iterdir()}
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        create_split(table, empty, **settings)


def test_publication_failure_cleans_up(table, settings, tmp_path, monkeypatch):
    original = _create.os.link

    def fail_on_manifest(source, destination):
        if source.name == "dataset.json":
            raise OSError("simulated write failure")
        return original(source, destination)

    monkeypatch.setattr(_create.os, "link", fail_on_manifest)
    with pytest.raises(OSError, match="simulated"):
        create_split(table, tmp_path / "v1", **settings)
    assert list(tmp_path.iterdir()) == []


def test_concurrent_creators_have_one_winner(table, settings, tmp_path):
    def attempt(_):
        try:
            create_split(table, tmp_path / "v1", **settings)
            return "created"
        except FileExistsError:
            return "exists"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == ["created", "exists"]
    assert set(p.name for p in (tmp_path / "v1").iterdir()) == {
        "dataset.json", "data.parquet", "split.json",
    }


@pytest.mark.parametrize("dtype", [pa.decimal128(5, 2), pa.decimal256(40, 2)])
@pytest.mark.parametrize("column", ["temperature", "outcome", "notes"])
def test_arrow_decimals_are_rejected_before_publication(table, settings, tmp_path, dtype, column):
    table = table.reset_index(drop=True)
    table[column] = pd.Series([Decimal("1.00"), Decimal("2.00")] * 20,
                              dtype=pd.ArrowDtype(dtype))
    with pytest.raises(ValueError, match="Unsupported dtype"):
        create_split(table, tmp_path / "v1", **settings)
    assert list(tmp_path.iterdir()) == []


def test_high_cardinality_stratification_rejects_before_grouping(settings, tmp_path, monkeypatch):
    count = 10_000
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(count)],
        "temperature": np.arange(count), "pressure": np.arange(count),
        "outcome": np.arange(count),
    })

    def grouping_is_unnecessary(*args, **kwargs):
        raise AssertionError("Rare classes must be rejected before scanning or sorting groups")

    monkeypatch.setattr(_create.np, "flatnonzero", grouping_is_unnecessary)
    monkeypatch.setattr(_create.np, "argsort", grouping_is_unnecessary)
    with pytest.raises(ValueError, match="at least 3 samples per class"):
        create_split(table, tmp_path / "v1", **settings, stratify=True)
    assert not (tmp_path / "v1").exists()


def test_valid_many_class_stratification_avoids_per_class_scans(settings, tmp_path, monkeypatch):
    classes = 500
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(classes * 3)],
        "temperature": np.arange(classes * 3), "pressure": np.arange(classes * 3),
        "outcome": np.tile(np.arange(classes), 3),
    })

    original = _create.np.flatnonzero
    scanned = 0

    def bounded_scans(values):
        nonlocal scanned
        scanned += np.asarray(values).size
        assert scanned <= 2 * len(table), "Grouping must not scan all rows once per class"
        return original(values)

    monkeypatch.setattr(_create.np, "flatnonzero", bounded_scans)
    path = create_split(table, tmp_path / "v1", **settings, stratify=True)
    split = json.loads((path / "split.json").read_text())
    indexed = table.set_index("sample_id")
    members = []
    for ids in split["ids"].values():
        assert len(ids) == classes
        assert set(indexed.loc[ids, "outcome"]) == set(range(classes))
        members.extend(ids)
    assert len(set(members)) == len(table)


def test_optimized_grouping_preserves_random_v1_assignments():
    table = pd.DataFrame({
        "id": [f"s{i}" for i in range(12)],
        "target": [2, 0, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1],
    })
    # Recorded before optimizing grouping; class order follows first occurrence.
    assert _create._membership(table, "id", "target", np.array([.7, .15, .15]), 42, True) == {
        "train": ["s9", "s10", "s7", "s6", "s3", "s11"],
        "validation": ["s8", "s1", "s2"], "test": ["s4", "s0", "s5"],
    }
