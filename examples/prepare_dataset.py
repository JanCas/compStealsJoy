"""Create a synthetic regression bundle once; pass a new destination to rerun."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from compStealsJoy import create_split


def main(destination: str) -> None:
    rng = np.random.default_rng(7)
    temperature = rng.normal(20, 3, 100)
    pressure = rng.normal(100, 5, 100)
    table = pd.DataFrame({
        "sample_id": [f"measurement-{i:03}" for i in range(100)],
        "temperature": temperature,
        "pressure": pressure,
        "outcome": 2 * temperature - .5 * pressure + rng.normal(0, .2, 100),
    })
    path = create_split(
        table, Path(destination), dataset_name="measurements", dataset_version="v1",
        id_column="sample_id", target_column="outcome",
        feature_columns=["temperature", "pressure"], seed=42,
    )
    print(path)


if __name__ == "__main__":
    main(sys.argv[1])
