import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_independent_model_projects_use_the_same_bundle(tmp_path):
    bundle = tmp_path / "shared" / "v1"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(
        [sys.executable, str(ROOT / "examples/prepare_dataset.py"), str(bundle)],
        cwd=tmp_path, env=env, check=True, capture_output=True, text=True,
    )
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    results = []
    for project in ("model_a", "model_b"):
        directory = ROOT / "examples" / project
        output = subprocess.run(
            [sys.executable, "run.py", str(bundle)], cwd=directory, env=env,
            check=True, capture_output=True, text=True,
        )
        results.append(json.loads(output.stdout))
    first, second = results
    assert first["fingerprint"] == second["fingerprint"]
    assert first["sample_ids"] == second["sample_ids"]
    assert {name: len(ids) for name, ids in first["sample_ids"].items()} == {
        "train": 70, "validation": 15, "test": 15,
    }
    assert second["validation_mse"] < first["validation_mse"]
    assert before == {path.name: path.read_bytes() for path in bundle.iterdir()}
