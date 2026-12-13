# PoultryGuard Final Consolidated Dataset Audit

**Audit date:** 2026-11-20  
**Audited source:** `datasets/broiler-chicken-hh3fw/`  
**Existing split release:** `datasets/derived/v1/`  
**Exploratory release:** `datasets/derived/v2_exploratory/`

## Result

The v1 manifests and JSON reports reconcile to **2,598** original images: 1,693 proposed train, 368 proposed validation, and 537 quarantine. The split seed is 42. All 259 original source-test rows are quarantined. The one exact SHA-256 duplicate pair is quarantined on both ends; its label files differ byte-for-byte, so its annotation consistency is unresolved. There are 398 filename-derived date-camera groups and **zero verified source groups**.

The v1 candidate report contains **405** pHash pairs, all unreviewed, with no automatically confirmed near-duplicates. Its stored partition counts are train/train 227, train/valid 111, train/test 51, valid/test 8, valid/valid 7, and test/test 1. A prior audit said 56 train/test candidates. The earlier run's candidate file and complete method/version settings are not present in the inspected artifacts, so the five-pair difference cannot be attributed reliably. The current 51 is the value in the generated candidate CSV and current JSON; the discrepancy remains unresolved rather than being explained speculatively. The current method string is recorded in `dataset_preparation_report.json` (32x32 grayscale OpenCV resize, 8x8 DCT, median of 63 AC coefficients, strict greater-than, Hamming distance <=4, exact-byte pairs excluded).

The split report records **75** unresolved candidate edges quarantined, touching 38 endpoint groups. The final v1 proposed split has no unresolved pHash edge spanning train and validation. The 405 pairs remain candidates only; none are treated as confirmed duplicates. The candidate CSV has empty manual decision fields.

## Annotation and structural audit

There are **131** zero-byte labels with `needs_review`: 93 from source train, 28 from source validation, and 10 from source test. Proposed assignments are 70 train, 17 validation, and 44 quarantine. None were changed or given synthetic boxes. The v1 validator JSON records 2,598 rows and zero structural errors; `invalid_records.csv` has only its header. All **2,598** source images decode at **1280×1280**. All **87,563** source boxes use class ID 0, and the source labels pass the manifest validator's YOLO row and normalized-coordinate checks. The only annotation uncertainty is the 131 zero-byte `needs_review` labels. In retained v2, all **1,974** images decode as 1280×1280 square images. Their annotations contain **74,828** chicken boxes (60,256 train; 14,572 validation), with no missing files or invalid non-empty annotations. `dataset_statistics.json` records image dimensions, aspect orientation, annotation status, per-split boxes, and exclusion reasons.

The v2 builder admits only proposed train/validation rows with a readable image, matching source SHA-256 values, matching dimensions, and non-empty YOLO rows that pass class-0, finite-value, normalized-coordinate, positive-size, and in-bounds checks. It copies images and labels; the original data is not altered. The v2 manifest and checksum file are the frozen record of the resulting release. See `datasets/derived/v2_exploratory/TRAINING_READINESS.md` and `dataset_statistics.json` for final generated counts and checks.

## Provenance and leakage

All 398 source groups are filename-derived date-camera proxies. They do not establish independent videos, dates of recording, farms, houses, or physical cameras. v2 preserves v1 group separation and verifies that no group identifier is shared by train and validation. This is a conservative development split, not proof of source independence.

The v1 exact duplicate pair stays outside the development split. The pHash audit is candidate generation only. v2 checks that no unresolved pHash candidate edge crosses the retained train and validation partitions. This check does not prove that all visual duplicates have been discovered.

## E0 configuration and evaluation limits

`models/train/chicken/args.yaml` identifies the training architecture as YOLO11n (`yolo11n.pt`), pretrained, 30 epochs, 512-pixel images, batch 16, optimizer `auto`, seed 0, deterministic mode, CPU, and `fraction: 0.6`. Its recorded model and dataset paths point to another machine and are not portable. The current E0 artifact hashes are `models/chicken.pt`: `0c315bda6aa3af6075b65d678c06d934115f4af9e2764242db2f4996c38f5517` and `models/chicken.onnx`: `4e83e111fe4201c062259fec2ff0dc2d9b0d3383991877cf96025ad842bc476d`. Neither file was modified by this preparation.

The locally available Python is 3.12.10, but local Python 3.12 has neither PyTorch nor Ultralytics installed. No unpinned training dependencies were installed. Training is prepared for a separate Kaggle GPU environment. E1 uses the YOLO11n architecture with explicit, reproducible settings, but it uses a larger image size, all eligible training examples, a fixed optimizer and a different seed than E0. It is therefore an exploratory candidate, not a controlled E0 ablation. No evaluation metric is claimed here.

The original test partition is quarantined because it has known training-source exposure. E1 validation metrics on v2 are exploratory. No verified external test footage is available; formal E0-versus-E1 evaluation requires a newly collected, independently sourced and frozen external test set.

## Integrity status

The builder is designed to refuse overwriting an existing v2 directory. It verifies each source hash before copying and each copied hash after copying. The release checksum manifest covers the release files. Source data, v1 artifacts, application code, and E0 weights were only read during this task. Before training, check the v2 `checksums.sha256` and run the commands in `E1_TRAINING_READINESS.md`.
