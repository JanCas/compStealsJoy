# Project instructions

## Purpose and current status

compStealsJoy helps independent machine-learning projects share reproducible dataset splits. Read [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) before changing the project.

The user has authorized implementation of the first release. Keep work within the scope below and check each implementation stage before continuing.

## First-release scope

- Provide `create_split()` and `load_split()` for in-memory pandas tabular data with independent samples.
- Work with static datasets. Dataset growth, appending samples, and preserving assignments across extensions are outside the current scope; revisit only if the user requests them.
- Save one immutable dataset-and-split bundle containing `data.parquet`, `dataset.json`, and `split.json`.
- Require explicit dataset identity, feature selection, stable sample IDs, and saved ordered membership.
- Keep preprocessing, model training, metrics, and model-specific adapters in consuming projects.
- Defer multiple named splits, automatic version naming, cross-validation, CLI/UI, cloud services, and experiment tracking.

## Correctness requirements

- Never overwrite an existing bundle or silently switch consumers to a newer version.
- Preserve sample identity independently of pandas row indexes.
- Load saved membership without generating another random split.
- Return aligned features and targets in saved sample order, preserving declared feature order.
- Include data, membership, and interpretation metadata in integrity verification.
- Keep format version, dataset version label, and splitting-algorithm version distinct.
- Validate complete, disjoint assignments and reject malformed or incompatible bundles.
- Document approximate proportions, deterministic rounding, and infeasible stratification behavior.
- Do not claim that membership validation establishes independence or prevents all leakage.

## Implementation approach, once requested

- Keep the public API and internal structure small; follow the plan rather than adding speculative flexibility.
- Use pandas, NumPy, and PyArrow; use pytest for focused correctness tests.
- Support Python 3.12 and newer; develop on Python 3.13 and verify against Python 3.12.
- Publish bundles only when complete, handling failures and destination collisions without replacing existing data.
- Test reproducibility, alignment, integrity, split allocation, and immutability with meaningful cases.
- Provide examples of two independent model projects loading the same bundle.
- Update the plan when an explicitly agreed design decision changes. Explain unresolved decisions before relying on them.

## Working conventions

- Do not commit real datasets, generated bundles, secrets, or large artifacts. Use small synthetic fixtures when implementation is authorized.
- Run checks appropriate to the changes and report their outcome. Documentation-only edits do not require implementation tests.
- Use sub-agents only when the user explicitly requests them or applicable instructions require them.
