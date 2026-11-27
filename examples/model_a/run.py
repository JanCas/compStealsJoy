"""An independent project: fit a training-mean baseline and validate it."""

import json
import sys

import numpy as np

from compStealsJoy import load_split


def main(source: str) -> None:
    split = load_split(source)
    prediction = split.train.y.mean()
    mse = np.mean((split.validation.y.to_numpy() - prediction) ** 2)
    print(json.dumps({
        "model": "training_mean",
        "fingerprint": split.fingerprint,
        "validation_mse": float(mse),
        "sample_ids": {name: getattr(split, name).ids.tolist()
                       for name in ("train", "validation", "test")},
    }))


if __name__ == "__main__":
    main(sys.argv[1])
