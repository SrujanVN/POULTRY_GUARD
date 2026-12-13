# Dataset Preparation Toolkit

All tools read the source dataset and write generated artifacts to `datasets/derived/v1/`. They do not edit, move, or delete original images or labels. The split utility requires a pHash candidate file and refuses to treat unknown-lineage images as independent source groups.

## Run order

From the project root, using the Python 3.12 environment with OpenCV installed:

```powershell
.venv312\Scripts\python.exe tools\dataset_preparation\build_manifest.py
.venv312\Scripts\python.exe tools\dataset_preparation\validate_manifest.py
.venv312\Scripts\python.exe tools\dataset_preparation\audit_duplicates.py
.venv312\Scripts\python.exe tools\dataset_preparation\build_group_splits.py
.venv312\Scripts\python.exe tools\dataset_preparation\validate_manifest.py --manifest datasets\derived\v1\group_split_manifest.csv --out-dir datasets\derived\v1\group_split_validation
.venv312\Scripts\python.exe tools\dataset_preparation\dataset_report.py --validation-json datasets\derived\v1\group_split_validation\manifest_validation.json
```

Each writer refuses to replace its generated output unless `--force` is provided. Re-running the duplicate audit with `--force` preserves review decisions for candidate pairs that remain in the regenerated candidate list.

## Manual near-duplicate review

Open `datasets/derived/v1/phash_candidates.csv` and inspect each candidate pair. Fill `review_decision` with one of:

- `confirmed_related`: review confirms the images belong to the same source/augmentation family; their source groups are joined before splitting. This does **not** claim an exact duplicate.
- `reviewed_distinct`: manual review finds no source relationship or duplicate; the groups may be assigned separately.
- `quarantine`: unresolved or unsuitable pair; the involved source groups are held out of train/validation.

Record reviewer and rationale in the adjacent columns. Do not change `confirmed_duplicate`; exact duplicates are determined only from byte-level SHA-256. Unreviewed candidate edges that would cross proposed train/validation are conservatively quarantined, with the candidate marked in `near_duplicate_review_status`.

## Provenance policy

The GEL v9 export currently has no verified source IDs, augmentation parent IDs, or session manifest. Parsed date-camera values are marked `date_camera_proxy`; they are not verified source identity. An unparseable row receives `source_group_id=unknown`, `source_group_basis=unknown`, and quarantine status. Do not change unknown to a proxy or verified basis without evidence.

The old source `test` partition always remains `quarantine`. Any exact-duplicate development image that also occurs in source test is quarantined with its exact component. A group split from this dataset is for development organization only; it is not an independent E0 test set. Collect a separate external test set for model evaluation.
