# compStealsJoy: First-Release Implementation Plan

Status: first-release implementation complete. Each stage was checked before continuing. Support Python 3.12 and newer; develop on Python 3.13.

The first release provides two functions, one immutable dataset-and-split format, and verified loading from separate model projects. The current scope is static datasets; dataset extension is not on the active roadmap.

## 1. First-release scope

Support static datasets of independent samples in a pandas DataFrame that fits in memory, with:

- One unique sample ID column.
- One target column.
- Explicitly selected feature columns.
- One random train/validation/test split, optionally stratified for classification.

Each saved folder represents a complete dataset-and-split bundle. Changing the data, features, target, or split creates a new bundle at a new destination.

Leave out preprocessing, model training, metrics, cross-validation, automatic version naming, and version extension.

## 2. Public API

Create the bundle once:

```python
from compStealsJoy import create_split

dataset_path = create_split(
    data=df,
    destination="/shared/datasets/measurements/v1",
    dataset_name="measurements",
    dataset_version="v1",
    id_column="sample_id",
    target_column="outcome",
    feature_columns=["temperature", "pressure", "duration"],
    train_fraction=0.70,
    validation_fraction=0.15,
    test_fraction=0.15,
    seed=42,
    stratify=True,
)
```

`create_split()` returns the saved folder's `Path`, without loading another copy into memory.

Both model projects use:

```python
from compStealsJoy import load_split

split = load_split("/shared/datasets/measurements/v1")

split.train.X
split.train.y
split.train.ids

# Same attributes for validation and test.
split.dataset_name
split.dataset_version
split.fingerprint
```

`X` contains the specified features in their declared order. `X` and `y` share sample IDs as their index; `ids` exposes that ordered index. Loading preserves raw values and dtypes without encoding, scaling, or imputing them.

These examples describe the first-release API.

## 3. Saved format

```text
measurements/v1/
  data.parquet
  dataset.json
  split.json
```

- `data.parquet`: complete input-table snapshot, saved without the original pandas index.
- `dataset.json`: format version, explicit dataset name/version, column roles, ordered feature names, stored Arrow schema (names, dtypes, and nullability), and checksums. Verify the stored schema rather than environment-dependent pandas dtype names.
- `split.json`: ordered sample IDs for each subset, seed, fractions, stratification setting, splitting-algorithm version, and achieved counts.

Moving the folder does not change its identity. Model projects obtain its location through their own configuration.

The fingerprint covers the data checksum, ordered membership, and interpretation metadata. It identifies the saved representation; rewriting equivalent data may produce a different fingerprint. The fingerprint calculation must exclude its own stored value.

New bundles use format version `2`, adding explicit categorical definitions to the manifest. Each categorical column stores an `ordered` flag, category index dtype, and a base64 Arrow IPC encoding of its category index, preserving value types, ordering, unused levels, and numeric precision. The loader accepts legacy version `1` bundles, but cannot recover numeric/Boolean category information already lost in those files. Older loaders reject version `2`.

## 4. Input and splitting rules

For the initial format:

- Require unique string column names and unique, nonempty string sample IDs. Reject unsupported IDs rather than converting them silently.
- Require distinct ID, target, and feature columns.
- Support numeric, Boolean, string, and categorical columns; reject arbitrary Python objects.
- Restrict numeric columns to integer and floating-point types; reject decimal columns, including Arrow-backed decimals, before publication.
- Reject missing target values. Preserve missing feature values for callers to handle.
- Require positive train/validation/test fractions that sum to one.

Sample IDs must keep identifying the same observation after sorting or filtering. Regenerating IDs from row positions does not provide that guarantee.

Use a local seeded random generator. Creation guarantees repeatability for the same ordered input, settings, and algorithm version. Row-order-independent creation is not promised.

For stratification, allocate each class approximately according to the requested fractions, requiring representation in all three subsets. Define deterministic integer rounding and tie-breaking, and reject infeasible requests with class counts and an explanation. Record achieved sizes because proportions may not be exact. Do not infer classification or enable stratification from the target dtype.

Count classes before constructing groups to reject infeasible requests promptly, reporting up to ten class counts. Use one stable sort for valid grouping rather than scanning every row for every class. Preserve original seeded `random-v1` assignments.

## 5. Immutable creation and strict loading

`create_split()` validates and stages files before reserving the destination exclusively. Publish the data and split files with same-filesystem hard links, then publish the manifest last as the completion marker. Existing destinations are never overwritten, including when two creators target the same location. Handled failures clean up the reservation; interrupted folders without a manifest are incomplete and rejected by loading. The destination filesystem must support hard links.

`load_split()` verifies:

- Supported format and expected schema.
- Checksums and interpretation metadata.
- Unique, valid sample IDs.
- No duplicate assignments or overlap.
- No unknown or unassigned samples.

It then returns subsets in their saved order, with aligned features and targets. Editing returned DataFrames changes only the in-memory objects.

Verification reads the saved artifacts; this release does not promise lazy loading or inexpensive metadata-only checks.

Direct-file consumers must follow the saved ID ordering and align features and targets by sample ID.

## 6. Implementation sequence and verification

1. Define the file schema, fingerprint rules, and small return-data classes.
2. Implement creation, validation, and safe publication.
3. Implement verified loading and ordered subset reconstruction.
4. Add focused tests and two-project usage examples.

Essential tests cover:

- Identical ordered samples and aligned features/targets from separate processes.
- Alignment despite unusual or shuffled input indexes.
- Deterministic creation for identical ordered input and settings.
- Fraction validation, rounding, and rare-class behavior.
- Invalid IDs, duplicate assignments, overlaps, unknown IDs, and omissions.
- Altered data, membership, or interpretation metadata.
- Failed creation and destination collisions without modifying an existing bundle.

Use pandas, NumPy, and PyArrow, with pytest for tests. No model-specific adapters are needed.

## 7. Versioning and caller responsibilities

Dataset versions label fixed snapshots. Each bundle's data and assignments remain unchanged so model projects can reuse the same evaluation samples. A separately prepared dataset or configuration can be saved as a separate bundle; version labels do not imply automatic updates or inherited assignments.

Growing datasets, appending samples, and extending training data while preserving holdouts are outside the current scope. Revisit these only if the user requests them.

Reproducible membership does not establish sample independence or prevent every form of leakage. Callers remain responsible for independent observations, appropriate features, and fitting preprocessing only on training data.

Model comparisons should use the same saved dataset-and-split bundle. Repeatedly tuning against test results undermines the test set's role as a final evaluation.

## 8. Deferred work

- Multiple named splits per dataset.
- External-data references and larger-than-memory loading.
- CLI, UI, database, cloud integration, cross-validation, and experiment tracking.

## Acceptance criterion

The release is complete when two separate model projects can load the same bundle and receive identical ordered samples, features, and targets, and an existing bundle cannot be silently changed or replaced.

## Verification results

- Format/fingerprint stage: 6 tests passed on Python 3.13.
- Creation stage: 33 tests passed, including concurrent destination collisions and failed-publication cleanup.
- Loading stage: 57 tests passed, including aligned ordered samples, metadata/data changes, incomplete bundles, and supported dtypes.
- Initial workflow: 59 tests passed on both Python 3.13.12 and Python 3.12.15, including cross-environment loading in both directions and independent model-project subprocesses.
- Python 3.13 dependency set: pandas 3.1.1, NumPy 2.5.5, PyArrow 26.0.1.
- Python 3.12 compatibility set: pandas 2.2.0, NumPy 1.26.4, PyArrow 15.0.0.
- Cross-environment verification exposed pandas string dtype-name differences; manifest schema verification now uses the stored Arrow schema.

## Review fixes and regression coverage

1. Preserve numeric, Boolean, and string categorical domains explicitly. Regression tests cover feature and target categories, ordering, unused levels, missing values, large unsigned integers, infinite floating-point labels, empty domains, object-typed domains, and named category indexes. Check malformed definitions, fingerprint coverage, and legacy version 1 loading.
2. Reject Arrow decimal128/decimal256 columns before publication, including target and unused metadata columns. Confirm supported Arrow integer, float, and Boolean columns still load.
3. Count classes before grouping, then use one stable sort to avoid repeated full scans. Regression tests cover early rare-class rejection, valid many-class datasets, and unchanged recorded random-v1 assignments.
4. Expanded cross-environment categorical testing exposed reader-dependent Arrow dictionary index widths. Schema comparison ignores that encoding detail while retaining logical type, order, name, and nullability checks; file bytes remain fully checksummed.

Final review-fix verification: **95 tests passed on Python 3.13.12 and 95 tests passed on Python 3.12.15**, with both cross-environment tests enabled in each direction. Each fix's focused regression checks passed before continuing to the next fix.
