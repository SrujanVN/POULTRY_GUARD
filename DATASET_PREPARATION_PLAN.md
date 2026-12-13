# PoultryGuard Dataset Preparation Plan

**Status:** Plan only; no dataset files changed and no training started.  
**Scope:** Prepare leakage-resistant train/validation data and an independent external test set for chicken detection.

## Findings that guide this plan

- Local export: `datasets/broiler-chicken-hh3fw/`, Roboflow `gel/broiler-chicken-hh3fw`, version 9, exported 2025-07-08. It has 2,598 1280×1280 images and YOLO labels. `README.roboflow.txt` says three augmented versions were made per source image, but the augmentation list is blank.
- The export has no per-image source asset ID, augmentation-parent ID, original video ID, or split lineage manifest. Its `data.yaml` has only split paths and class names. These identifiers cannot be recovered from local files with confidence.
- Roboflow's public project page records the project and published version history, but the publicly visible version record does not establish image-to-parent mappings. Ask the project owner/custodian for the original media and version-9 export metadata; request image IDs, parent/source IDs, augmentation recipe/lineage, split assignment, upload batch, and original video/frame timestamps. If accessible, download an archival export from the authorized project account and inspect its metadata before assuming it restores lineage. [Roboflow project page](https://universe.roboflow.com/gel/broiler-chicken-hh3fw), [Roboflow dataset download documentation](https://docs.roboflow.com/roboflow/roboflow-jp/universe/universe-dtasettowodaunrdosuru)
- Existing filename-derived `date + camera` grouping is usable as a conservative **proxy** for preventing group overlap between newly defined train and validation subsets. It is not proof of original-image lineage. There are 398 parsed groups, with 370 in current train and 255 in current valid; 231 groups cross those two splits. Date/camera alone can conflate sessions or fail to join renamed exports. Use it as a first pass, combine it with exact hashes and reviewed near-duplicate components, and label this split as proxy-group-disjoint.
- Do not use any current `test` images as the independent test set. That test set overlaps train by 158 date-camera groups and validation by 129, includes an exact train duplicate with inconsistent box coordinates, and has 56 train/test pHash≤4 candidate pairs. Do not create an E0 test set by regrouping or carving up this dataset: E0 was already trained with this dataset and the old held-out boundary does not undo exposure.

## Stage A — recover provenance, without changing the export

1. Preserve the current dataset directory and its files. Record a read-only inventory and SHA-256 hashes of all images, labels, YAML, and README files into a separate audit record when implementation is approved.
2. Ask an authorized Roboflow project owner for version 9's source/parent mapping and, if available, the pre-augmentation originals or source-video assets. Do not use an API key in a notebook committed to the repository; retrieve credentials through Kaggle Secrets or another private mechanism.
3. Request original IDs, parent IDs, augmentation transform metadata, source recording/video ID, physical camera ID, site/house ID, capture timestamps/time zone, and original split IDs. A UUID present only in a regenerated download is not sufficient unless it can be joined to the original asset.
4. Compare recovered metadata to the export via original image hash, robust visual matching, and documented manual review. Store joins and confidence; never infer a parent solely from filename resemblance.
5. If the custodian cannot provide a provable mapping, record provenance as unknown. Continue with proxy grouping for training/validation and collect a truly external test set.

## Stage B — make a conservative train/validation pool

1. Define a sample as an image-label pair. Validate image decoding, one-to-one pair existence, YOLO row syntax, finite normalized coordinates, positive box dimensions, in-bounds boxes, and class ID 0. Visually review empty-label samples and dense/small-bird cases; empty labels may be negative scenes or annotation omissions.
2. Create duplicate relationships using exact SHA-256 first. Run pHash/SSIM or local-feature review for candidates, but do not automatically merge every low pHash distance: repeated flock layouts can look alike. Human review must confirm same pixels, same frame, crop, resized/exported copy, or known augmentation.
3. Form a source component by joining every confirmed same-original/augmentation family and every frame from the same recording session/video. Where source metadata is absent, use normalized filename date+camera as a proxy group. Add exact duplicate and manually confirmed near-duplicate edges even if filenames disagree. Record why each component was joined.
4. Make a new derived split assignment outside the original dataset tree (for example `derived/v1/manifest.csv` and linked/copy-once data after approval). Keep all members of each group/component in one split. Use a deterministic seeded group-level assignment; balance only at group level for image count, bird-count density bins, and empty/nonempty scenes. Do not split adjacent frames across subsets.
5. Use only groups originally assigned to train/valid for the E1 development pool. The existing split labels are not evidence of independence. Exclude or quarantine ambiguous duplicate components from training until reviewed. Do not add the old test split to E1 training without a documented new split assignment and leakage audit.
6. Re-run overlap checks on the proposed manifest: zero group IDs across train/validation; zero exact hashes across splits; zero unreviewed high-similarity candidate crossing splits. Record remaining unresolved candidates and the limitations of proxy grouping.

## Stage C — collect a genuinely independent test set

Collect new original footage after E0's training, from farms/houses and physical cameras absent from the GEL collection and any E0 training inputs. The GEL project description identifies two broiler houses in eastern Switzerland and nine cameras per house; avoid that project/source footage entirely, including alternate exports or frames. Prefer multiple farms, camera models/mounts, lighting conditions, flock ages, and recording dates that reflect intended deployment. Exact sample and confidence-interval targets are specified in `EXTERNAL_TEST_DATA_REQUIREMENTS.md`.

Select and freeze the test frames before running model predictions. Keep video/session/farm groups intact. Annotators must not see E0/E1 predictions. Preserve source video, frame timestamps, extraction code/config, consent/permissions, and label adjudication log under controlled storage.

## Stage D — fixed evaluation shared by E0 and E1

1. Freeze the external test manifest, image/label hashes, sampling protocol, annotation version, and evaluation code/config as a named immutable release (for example `external-test-v1`). Never train or tune on it.
2. Keep identical test image bytes and GT labels for each model. Use the same 640 RGB letterbox preprocessing, score threshold, NMS IoU, max detections, box coordinate conversion, and matching/AP implementation where each artifact is compatible. Record any model-specific adapter differences.
3. Evaluate E0 and E1 artifacts against those exact rows. Report detection precision/recall, AP at IoU .50 and .50:.05:.95, count MAE/bias, dense-scene and small-box subsets, per-site/camera/lighting strata, and latency with hardware/provider details. Bootstrap confidence intervals by source recording/farm group, not by individual frame.
4. Evaluate both the PyTorch and ONNX forms when possible. Check parity on fixed images and save hashes of the weights and ONNX graph. Do not export E1 over `models/chicken.onnx`; use versioned candidate paths. The current E0 ONNX is available for this comparison; ensure the E0 `.pt` used for comparison is exactly the frozen checkpoint hash in the prior audit.
5. Publish a comparison only when both score against the same frozen independent set and evaluator. Label the old GEL-test results as contaminated diagnostics, not external-test results.

## Release gates

- **Provenance gate:** recovered lineage recorded, or unknown lineage explicitly accepted for the development-only proxy split.
- **Data quality gate:** all files pair and parse; empty labels policy is resolved; duplicate annotation disagreements are adjudicated or quarantined.
- **Split gate:** source components are disjoint across train/validation; duplicate scan complete; no test footage appears in training, validation, tuning, or model selection.
- **External-test gate:** source independence from E0 demonstrated by acquisition provenance; annotation blind/adjudicated; manifest and hashes frozen.
- **Evaluation gate:** E0/E1 use identical external rows, fixed thresholds/preprocessing/evaluator, with group-level uncertainty and recorded artifact hashes.

## Non-destructive constraints

This document is a plan. Do not edit original images, labels, split YAML, or model files; do not move/delete files; do not synthesize labels; do not train until separately approved. Any future derived manifest, export, or corrected labels must live in a new versioned location and retain links to original file hashes.
