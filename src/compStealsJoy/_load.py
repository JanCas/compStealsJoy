"""Load saved membership only after structural and content verification."""

from io import BytesIO
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from ._categoricals import restore_categories
from ._format import (
    ALGORITHM_VERSION, FORMAT_VERSION, SUBSETS, checksum, fingerprint,
    json_bytes, parquet_schema, read_json, schemas_match,
)
from ._types import DatasetSplit, Subset
from ._validation import nonempty_string, validate_frame, validate_settings


def _fields(value: object, expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Invalid fields in {label}; expected {sorted(expected)}")


def _validate_metadata(manifest: dict, split: dict) -> None:
    version = manifest.get("format_version")
    if type(version) is not int or version not in (1, FORMAT_VERSION):
        raise ValueError(f"Unsupported format version: {version!r}")
    expected = {
        "format_version", "dataset_name", "dataset_version", "id_column",
        "target_column", "feature_columns", "schema", "row_count",
        "data_sha256", "split_sha256", "fingerprint",
    }
    if version == FORMAT_VERSION:
        expected.add("categoricals")
    _fields(manifest, expected, "dataset.json")
    for key in ("dataset_name", "dataset_version", "id_column", "target_column"):
        nonempty_string(manifest[key], key)
    for key in ("data_sha256", "split_sha256", "fingerprint"):
        value = manifest[key]
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"Invalid {key}")
    if type(manifest["row_count"]) is not int or manifest["row_count"] < 3:
        raise ValueError("row_count must be an integer of at least 3")
    if not isinstance(manifest["schema"], list):
        raise ValueError("schema must be a list of column descriptions")
    for column in manifest["schema"]:
        _fields(column, {"name", "dtype", "nullable"}, "schema column")
        if not isinstance(column["name"], str) or not isinstance(column["dtype"], str):
            raise ValueError("Schema names and dtypes must be strings")
        if type(column["nullable"]) is not bool:
            raise ValueError("Schema nullability must be Boolean")
    _fields(split, {"algorithm_version", "seed", "stratify", "fractions", "counts", "ids"},
            "split.json")
    if split["algorithm_version"] != ALGORITHM_VERSION:
        raise ValueError(f"Unsupported splitting algorithm: {split['algorithm_version']!r}")
    validate_settings(split["fractions"], split["seed"], split["stratify"])
    _fields(split["counts"], set(SUBSETS), "split counts")
    _fields(split["ids"], set(SUBSETS), "split IDs")
    for name in SUBSETS:
        ids = split["ids"][name]
        count = split["counts"][name]
        if type(count) is not int or count <= 0:
            raise ValueError(f"Invalid count for {name}")
        if not isinstance(ids, list) or len(ids) != count:
            raise ValueError(f"Saved count does not match ID list for {name}")
        if not all(isinstance(v, str) and v.strip() for v in ids):
            raise ValueError(f"Invalid sample IDs in {name}")
    if checksum(json_bytes(split)) != manifest["split_sha256"]:
        raise ValueError("Split checksum mismatch")
    if fingerprint(manifest, split) != manifest["fingerprint"]:
        raise ValueError("Bundle fingerprint mismatch: metadata or membership changed")


def load_split(source: str | Path) -> DatasetSplit:
    """Verify a complete bundle and return raw, aligned pandas subsets.

    Reads and verifies the full saved snapshot. Membership and order come from
    split.json; no new splitting, preprocessing, or dtype inference is performed
    beyond decoding the saved Parquet table.
    """
    source = Path(source)
    manifest = read_json(source / "dataset.json")
    split = read_json(source / "split.json")
    _validate_metadata(manifest, split)
    try:
        content = (source / "data.parquet").read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read bundle data: {exc}") from exc
    if checksum(content) != manifest["data_sha256"]:
        raise ValueError("Data checksum mismatch")
    try:
        saved_schema = parquet_schema(content)
        table = pq.read_table(BytesIO(content))
        data = table.to_pandas()
    except (pa.ArrowException, ValueError, OSError) as exc:
        raise ValueError(f"Cannot decode bundle data: {exc}") from exc
    if len(data) != manifest["row_count"] or not schemas_match(saved_schema, manifest["schema"]):
        raise ValueError("Saved row count or schema does not match data")
    if manifest["format_version"] == FORMAT_VERSION:
        restore_categories(data, table, manifest["categoricals"])
    validate_frame(data, manifest["id_column"], manifest["target_column"],
                   manifest["feature_columns"])
    assigned = [sample_id for name in SUBSETS for sample_id in split["ids"][name]]
    if len(assigned) != len(set(assigned)):
        raise ValueError("Duplicate sample assignments within or across subsets")
    expected = set(data[manifest["id_column"]])
    if set(assigned) != expected:
        raise ValueError("Split has unknown or unassigned sample IDs")
    indexed = data.set_index(manifest["id_column"])
    subsets = {}
    for name in SUBSETS:
        rows = indexed.loc[split["ids"][name]]
        if (split["stratify"]
                and rows[manifest["target_column"]].nunique()
                != data[manifest["target_column"]].nunique()):
            raise ValueError(f"Stratified subset {name} is missing a class")
        subsets[name] = Subset(
            X=rows.loc[:, manifest["feature_columns"]].copy(),
            y=rows[manifest["target_column"]].copy(),
        )
    return DatasetSplit(**subsets, dataset_name=manifest["dataset_name"],
                        dataset_version=manifest["dataset_version"],
                        fingerprint=manifest["fingerprint"])
