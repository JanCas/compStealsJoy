"""In-memory views of a verified bundle."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Subset:
    """Raw features and targets, indexed in saved sample-ID order."""

    X: pd.DataFrame
    y: pd.Series

    @property
    def ids(self) -> pd.Index:
        return self.X.index


@dataclass(frozen=True)
class DatasetSplit:
    train: Subset
    validation: Subset
    test: Subset
    dataset_name: str
    dataset_version: str
    fingerprint: str
