# compStealsJoy

Create a train/validation/test split once and reuse the exact saved samples in
independent model projects. The current scope is static datasets of independent
tabular samples that fit in memory. Each bundle contains its own data snapshot
and saved membership.

## Why use it?

Comparing models is easier when they train and evaluate on the same observations.
Saving a random seed alone does not preserve a split if the input order or data
changes. compStealsJoy saves the actual sample assignments alongside a data snapshot.

- Reuse identical, ordered train/validation/test samples across model projects.
- Select features explicitly and keep features and targets aligned by sample ID.
- Verify data, membership, and interpretation metadata when loading a bundle.
- Use pandas, NumPy, scikit-learn, PyTorch, or another modeling framework in each
  consuming project; the package itself returns raw pandas objects.

## Installation

Python 3.12 or newer is required. Development uses Python 3.13.

Install directly from GitHub in each model project's environment:

```sh
python -m pip install "git+https://github.com/JanCas/compStealsJoy.git"
```

For local development and the examples:

```sh
git clone https://github.com/JanCas/compStealsJoy.git
cd compStealsJoy
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

For cross-environment verification, set `COMPSTEALSJOY_COMPAT_PYTHON` to a
second environment's Python executable when running pytest. That environment
must have the package dependencies installed. The test creates a bundle in the
current environment and checks its values and ordered membership in the other.
Without this setting, the two optional cross-environment tests are skipped.

Install this local package into each model project's environment, for example
with `python -m pip install /absolute/path/to/compStealsJoy`. No running service
or model-framework integration is required.

## Quickstart: create and reload a shared split

This example uses synthetic classification data and creates a local bundle.
Replace the DataFrame with your own static table when ready.

```python
import pandas as pd
from compStealsJoy import create_split, load_split

data = pd.DataFrame({
    "sample_id": [f"sample-{i:03}" for i in range(40)],
    "temperature": [20 + i / 10 for i in range(40)],
    "pressure": [100 + i for i in range(40)],
    "outcome": [i % 2 for i in range(40)],
})

path = create_split(
    data,
    "shared_datasets/measurements/v1",
    dataset_name="measurements",
    dataset_version="v1",
    id_column="sample_id",
    target_column="outcome",
    feature_columns=["temperature", "pressure"],
    train_fraction=0.70,
    validation_fraction=0.15,
    test_fraction=0.15,
    seed=42,
    stratify=True,
)

split = load_split(path)
print(len(split.train.X), len(split.validation.X), len(split.test.X))
# 28 6 6
```

`create_split()` returns a `pathlib.Path`. Its destination must not already exist,
even as an empty directory. Dataset name and version are explicit labels; moving
the bundle does not change them. `stratify` defaults to `False`; enable it explicitly
for classification when every class has at least three observations.

## Load from either model project

Configure both projects with the same absolute bundle path:

```python
from compStealsJoy import load_split

split = load_split("/absolute/path/to/shared_datasets/measurements/v1")

X_train, y_train = split.train.X, split.train.y
X_validation, y_validation = split.validation.X, split.validation.y
X_test, y_test = split.test.X, split.test.y

print(split.train.ids)
print(split.dataset_name, split.dataset_version, split.fingerprint)
```

`X` is a DataFrame with exactly the declared features in their declared order.
`y` is a Series. Both are indexed by sample ID in saved order; `ids` is that ordered
index. The original pandas index is discarded when saving. No new random split
is generated during loading. Returned objects can be edited without changing the
saved bundle.

## Input and allocation rules

- IDs must be unique, nonempty strings, stable across sorting and filtering.
  Numeric IDs are rejected rather than silently converted.
- Column names must be unique strings. ID, target, and feature columns must be
  distinct; features must be supplied as a nonempty list.
- All saved columns, including unused metadata, must contain supported numeric,
  Boolean, string, or categorical values. Arbitrary Python objects, datetimes,
  complex numbers, and nested values are outside this release's schema.
  Numeric types are integer and floating-point types; decimal columns, including
  Arrow-backed decimals, are rejected during input validation.
- Categorical definitions retain their value types, ordering, and unused levels,
  including numeric and Boolean categories and missing feature values.
- Targets cannot be missing. Missing feature values are preserved. Encoding,
  scaling, imputation, and feature suitability remain the caller's responsibility.
- All three fractions must be finite and positive, summing to one within `1e-12`.
  They are normalized before allocation. All three subsets are required.
- Integer allocation begins with `floor(sample_count * fraction)`, raised to a
  minimum of one per subset. Remaining samples go to the subset with the greatest
  quota deficit. If the minimums overallocate, remove samples from subsets above
  one with the greatest quota excess. Ties follow train, validation, then test.
- With stratification, allocate each observed class separately using that rule,
  then shuffle each resulting subset. Every class needs at least three samples.
  Unused categorical levels are not observed classes. Overall counts and class
  proportions are approximate, especially for small datasets.
  Rare classes are checked before grouping; error messages show up to ten class
  counts. Valid grouping uses one stable sort, preserving first-occurrence class
  order and original row order within each class without repeated full scans.
- Creation repeats for identical ordered input, settings, and algorithm version.
  Reordering input can change membership. Algorithm `random-v1` uses local NumPy
  PCG64 state and never changes NumPy's global random state.

Creation uses `ValueError` for invalid input and `FileExistsError` for an existing
destination. Storage failures propagate as filesystem or Parquet errors.
Loading rejects malformed, incomplete, incompatible, or changed bundles with
`ValueError`.

## Bundle format and integrity

```text
measurements/v1/
  data.parquet
  dataset.json
  split.json
```

- `data.parquet` is the complete table snapshot, without its original index.
- `dataset.json` holds format version `2`, explicit labels, column roles, ordered
  feature names, stored Arrow dtype/nullability descriptions, row count,
  checksums, and fingerprint. Schema verification uses the saved representation;
  pandas string dtype names may differ between consumer environments.
  Verification ignores dictionary index-width differences reported by Arrow
  readers, while still checking logical value types, order, and nullability.
  Its `categoricals` mapping stores each categorical column's `ordered` flag,
  category index `dtype`, and `categories_arrow`: a base64-encoded Arrow IPC
  stream containing the category index, including unused levels and original
  value types. This avoids JSON numeric precision loss and supports infinite
  floating-point labels.
- `split.json` holds algorithm version `random-v1`, seed, stratification flag,
  normalized fractions, achieved counts, and ordered IDs for all three subsets.

The data checksum is SHA-256 of the Parquet bytes. The split checksum hashes
canonical JSON: sorted object keys, compact separators, UTF-8 without ASCII
escaping, and no non-finite constants. Whitespace and object-key order in saved
JSON are immaterial; order within ID and feature lists matters.

The bundle fingerprint hashes canonical JSON of
`{"dataset": manifest_without_fingerprint, "split": split_metadata}`. This covers
interpretation metadata as well as data and membership. It identifies a saved
representation, not logical equivalence across different Parquet encodings.

The loader also accepts existing format version `1` bundles. Those bundles lack
explicit category definitions, so numeric/Boolean categorical information already
lost during serialization cannot be recovered. Recreate such bundles from their
original data to preserve that information. Older loaders reject format `2`
rather than silently discarding its category definitions.

Creation prepares files in a temporary sibling folder, exclusively reserves the
destination, then publishes data and split files using same-filesystem hard links.
The manifest is published last as the completion marker. Handled failures remove
the reserved folder; an interrupted incomplete folder is rejected by the loader
and must be removed or a new destination chosen before retrying. Existing bundles
are never replaced. The destination filesystem must support hard links.

Loading verifies metadata, checksums, schema, IDs, coverage, and disjointness before
returning data. It reads the complete snapshot and creates pandas subsets; account
for the snapshot bytes and intermediate tables when planning memory use.

For direct use without the library, join IDs from `split.json` to the ID column in
the Parquet table, preserving saved ID order. Select the declared features in
manifest order and the declared target. A membership filter alone may reorder
rows; do not align features and targets by an old DataFrame index.
For categorical semantics, decode each `categories_arrow` payload as an Arrow IPC
stream and reconstruct categories using its index values and `ordered` flag.
Pandas readers obtain the saved Index with `category_table.to_pandas().index`,
casting to the declared category `dtype` if needed.
Use exact Arrow values when reconstructing categories: nullable integer labels
may otherwise become floats and lose precision during pandas decoding.

## Run two independent example projects

The examples use only synthetic numeric regression data. The first model predicts
the training-target mean; the second fits linear least squares. They both report
validation error and their exact sample membership.

```sh
python examples/prepare_dataset.py /tmp/compStealsJoy-demo/v1
python examples/model_a/run.py /tmp/compStealsJoy-demo/v1
python examples/model_b/run.py /tmp/compStealsJoy-demo/v1
```

Use a new destination if that folder already exists. Once this package is installed,
each model script also runs from its own working directory. Keep each project's
bundle path in configuration and record its fingerprint with results.

## Versioning and evaluation

Version labels identify fixed dataset snapshots. Compare models on the same saved
bundle; its data and split membership remain unchanged across model projects.
Separately prepared datasets or configurations can use separate bundle destinations.
Keeping a name or version label the same does not guarantee identical data;
record the fingerprint.

Dataset growth, appending samples, and extending existing assignments are outside
the current scope.

Fit learned preprocessing only on training data. Use validation data for model
selection and reserve test results for final evaluation. The package verifies ID
membership, not observational independence or every possible source of leakage.

Multiple named splits, cross-validation, metrics tracking, CLI/UI,
cloud integration, and larger-than-memory data are deferred. See
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the agreed scope.
