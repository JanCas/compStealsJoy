import pandas as pd
import pytest


@pytest.fixture
def table():
    # A duplicate, non-default pandas index must never determine sample identity.
    return pd.DataFrame({
        "sample_id": [f"s-{i:03}" for i in range(40)],
        "temperature": [float(i) for i in range(40)],
        "pressure": [100 + i for i in range(40)],
        "outcome": [i % 2 for i in range(40)],
        "notes": ["unused metadata"] * 40,
    }, index=[9, 2] * 20)


@pytest.fixture
def settings():
    return dict(dataset_name="measurements", dataset_version="v1",
                id_column="sample_id", target_column="outcome",
                feature_columns=["pressure", "temperature"], seed=42)
