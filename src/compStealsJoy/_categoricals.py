"""Preserve category domains that Parquet does not retain for numeric labels."""

import base64
import binascii

import numpy as np
import pandas as pd
import pyarrow as pa


def encode_categories(data: pd.DataFrame) -> dict:
    definitions = {}
    for name in data.columns:
        series = data[name]
        if not isinstance(series.dtype, pd.CategoricalDtype):
            continue
        # Arrow IPC retains category value types, including large integers and
        # infinities, without lossy JSON number conversion or Python pickles.
        categories = pd.DataFrame(index=series.cat.categories)
        table = pa.Table.from_pandas(categories, preserve_index=True)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        definitions[name] = {
            "ordered": series.cat.ordered,
            "dtype": str(series.cat.categories.dtype),
            "categories_arrow": base64.b64encode(sink.getvalue().to_pybytes()).decode("ascii"),
        }
    return definitions


def restore_categories(data: pd.DataFrame, table: pa.Table, definitions: dict) -> None:
    if not isinstance(definitions, dict) or not set(definitions).issubset(data.columns):
        raise ValueError("Invalid categorical column definitions")
    for name, definition in definitions.items():
        if (not isinstance(definition, dict)
                or set(definition) != {"ordered", "dtype", "categories_arrow"}
                or type(definition["ordered"]) is not bool
                or not isinstance(definition["dtype"], str)
                or not isinstance(definition["categories_arrow"], str)):
            raise ValueError(f"Invalid categorical definition for {name!r}")
        try:
            content = base64.b64decode(definition["categories_arrow"], validate=True)
            with pa.ipc.open_stream(content) as reader:
                category_table = reader.read_all()
            category_frame = category_table.to_pandas()
            if len(category_frame.columns) != 0:
                raise ValueError("Expected a saved category index")
            categories = category_frame.index
            if str(categories.dtype) != definition["dtype"]:
                categories = categories.astype(definition["dtype"])
            dtype = pd.CategoricalDtype(categories=categories, ordered=definition["ordered"])
            # Decode from Arrow, not pandas: nullable integer labels can otherwise
            # become floats and lose precision before categorical reconstruction.
            column = table.column(name)
            values = pd.Index(column.to_pylist(), dtype=object)
            codes = categories.get_indexer(values)
            if np.any((codes < 0) & ~column.is_null().to_numpy()):
                raise ValueError("Data contains values outside the saved categories")
            data[name] = pd.Categorical.from_codes(codes, dtype=dtype)
        except (binascii.Error, pa.ArrowException, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot restore categories for {name!r}: {exc}") from exc
