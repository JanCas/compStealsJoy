"""Optional cross-environment regression, enabled with a second interpreter."""

import json
import os
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from compStealsJoy import create_split, load_split


def test_bundle_loads_in_another_python_environment(table, settings, tmp_path):
    other_python = os.environ.get("COMPSTEALSJOY_COMPAT_PYTHON")
    if not other_python:
        pytest.skip("Set COMPSTEALSJOY_COMPAT_PYTHON to a second environment's Python")
    path = create_split(table, tmp_path / "v1", **settings)
    current = load_split(path)
    script = """
import json, sys
from compStealsJoy import load_split
split = load_split(sys.argv[1])
print(json.dumps({
    "fingerprint": split.fingerprint,
    "subsets": {name: {
        "ids": getattr(split, name).ids.tolist(),
        "X": getattr(split, name).X.to_numpy().tolist(),
        "y": getattr(split, name).y.tolist(),
    } for name in ("train", "validation", "test")}
}))
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    output = subprocess.run([other_python, "-c", script, str(path)], env=env,
                            capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    other = json.loads(output.stdout)
    assert other["fingerprint"] == current.fingerprint
    for name in ("train", "validation", "test"):
        subset = getattr(current, name)
        assert other["subsets"][name] == {
            "ids": subset.ids.tolist(), "X": subset.X.to_numpy().tolist(),
            "y": subset.y.tolist(),
        }


def test_categorical_definitions_survive_another_environment(settings, tmp_path):
    other_python = os.environ.get("COMPSTEALSJOY_COMPAT_PYTHON")
    if not other_python:
        pytest.skip("Set COMPSTEALSJOY_COMPAT_PYTHON to a second environment's Python")
    table = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(12)],
        "temperature": pd.Categorical.from_codes(
            [0, 1, -1] * 4,
            categories=pd.Index([2**63 + 3, 2**63 + 1, 2**63 + 5], dtype="uint64"),
            ordered=True,
        ),
        "pressure": pd.Categorical([False, True, None] * 4, ordered=False),
        "string_category": pd.Categorical(
            ["a", "b", None] * 4, categories=["b", "a", "unused"], ordered=True,
        ),
        "outcome": pd.Categorical([True, False] * 6, categories=[False, True], ordered=True),
    })
    settings = {**settings, "feature_columns": [*settings["feature_columns"], "string_category"]}
    path = create_split(table, tmp_path / "v1", **settings, stratify=True)
    current = load_split(path)
    script = """
import json, sys
from compStealsJoy import load_split
split = load_split(sys.argv[1])
result = {}
for name in ('train', 'validation', 'test'):
    subset = getattr(split, name)
    columns = {column: subset.X[column] for column in subset.X.columns}
    columns['outcome'] = subset.y
    result[name] = {
        'ids': subset.ids.tolist(),
        'categories': {column: {
            'values': series.cat.categories.tolist(),
            'ordered': series.cat.ordered,
            'codes': series.cat.codes.tolist(),
            'dtype': 'string' if series.cat.categories.dtype.kind == 'O' else str(series.cat.categories.dtype),
        } for column, series in columns.items()}
    }
print(json.dumps(result))
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    output = subprocess.run([other_python, "-c", script, str(path)], env=env,
                            capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    other = json.loads(output.stdout)
    for name in ("train", "validation", "test"):
        subset = getattr(current, name)
        assert other[name]["ids"] == subset.ids.tolist()
        columns = {column: subset.X[column] for column in subset.X.columns}
        columns["outcome"] = subset.y
        for column, series in columns.items():
            assert other[name]["categories"][column] == {
                "values": series.cat.categories.tolist(), "ordered": series.cat.ordered,
                "codes": series.cat.codes.tolist(),
                "dtype": "string" if series.cat.categories.dtype.kind == "O" else str(series.cat.categories.dtype),
            }
