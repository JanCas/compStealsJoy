"""Versioned JSON encoding and content fingerprints for saved bundles."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

import pyarrow.parquet as pq


FORMAT_VERSION = 2
ALGORITHM_VERSION = "random-v1"
SUBSETS = ("train", "validation", "test")


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def checksum(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def parquet_schema(content: bytes) -> list[dict]:
    """Describe the saved Arrow schema, independent of pandas dtype defaults."""
    return [{"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
            for field in pq.read_schema(BytesIO(content))]


def schemas_match(first: list[dict], second: list[dict]) -> bool:
    """Arrow readers may widen dictionary indices without changing the data."""
    def normalized(schema: list[dict]) -> list[dict]:
        result = []
        for field in schema:
            dtype = field["dtype"]
            if dtype.startswith("dictionary<"):
                dtype = re.sub(r", indices=int(?:8|16|32|64)", "", dtype)
            result.append({**field, "dtype": dtype})
        return result

    return normalized(first) == normalized(second)


def fingerprint(manifest: dict, split: dict) -> str:
    metadata = {key: value for key, value in manifest.items() if key != "fingerprint"}
    return checksum(json_bytes({"dataset": metadata, "split": split}))


def _unique_keys(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    try:
        result = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
            parse_constant=lambda value: _reject_constant(value),
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Cannot read valid bundle metadata: {path.name}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def write_json(path: Path, value: dict) -> None:
    path.write_bytes(json_bytes(value) + b"\n")
