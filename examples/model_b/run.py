"""Another independent project: fit linear regression and validate it."""

import json
import sys

import numpy as np

from compStealsJoy import load_split


def main(source: str) -> None:
    split = load_split(source)
    train = np.column_stack([np.ones(len(split.train.X)), split.train.X.to_numpy()])
    validation = np.column_stack([
        np.ones(len(split.validation.X)), split.validation.X.to_numpy(),
    ])
    weights = np.linalg.lstsq(train, split.train.y.to_numpy(), rcond=None)[0]
    mse = np.mean((split.validation.y.to_numpy() - validation @ weights) ** 2)
    print(json.dumps({
        "model": "linear_regression",
        "fingerprint": split.fingerprint,
        "validation_mse": float(mse),
        "sample_ids": {name: getattr(split, name).ids.tolist()
                       for name in ("train", "validation", "test")},
    }))


if __name__ == "__main__":
    main(sys.argv[1])
