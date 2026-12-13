# PoultryGuard Model Integration Roadmap

**Status:** newly drafted from the user-provided Milestone 1 requirements because no prior `MODEL_INTEGRATION_ROADMAP.md` was found in the project, Downloads, attachments, or prior handover artifacts. It is therefore a proposed roadmap, not a pre-existing user document.

**Scope:** reliable chicken detection only. This roadmap does not authorize application changes, model replacement, or training of health, mortality, posture, or behavior classifiers.

## Gate 0 — Protect and identify E0

1. Record SHA-256, size, model metadata, source paths, and environment for `models/chicken.pt` and `models/chicken.onnx`.
2. Keep both artifacts immutable during the milestone. Produce any candidate under separate names and directories (for example `E1/chicken_E1.pt` and `E1/chicken_E1.onnx`).
3. Reproduce E0 metrics from code and state which backend, thresholds, evaluator, test set, and hardware were used. Do not copy historical report values into a new evaluation.
4. Label current GEL test metrics provisional if duplicate or source-group leakage is found.

**Exit:** an immutable E0 artifact record and a reproducible evaluation recipe exist.

## Gate 1 — Dataset integrity and independent evaluation data

1. Validate image/label pairing, decode, class IDs, YOLO row format, normalized box bounds, empty-label cases, and image dimensions.
2. Find exact duplicates with file hashes and near duplicates with a documented perceptual method; inspect candidates before treating them as duplicate groups.
3. Extract source groups from trustworthy source metadata (farm/house/camera/video/day/original-image ID); merge duplicate/augmentation relationships into the same group.
4. Create a group-disjoint train/validation partition. Keep validation out of gradient updates and tune only on validation.
5. Obtain a fresh, independent test set from source videos/farms/cameras not used for E0 or E1 training. If it cannot be obtained, mark E0/E1 generalization claims as limited and do not describe the existing split as independent.

**Exit:** split manifest and source provenance are saved; no exact duplicates or identified source groups cross the new train/validation/test boundaries; test is untouched by both model generations.

## Gate 2 — E1 Kaggle training

1. Use Python 3.12 and an explicitly recorded Kaggle GPU image, GPU model, CUDA/PyTorch/Ultralytics versions, and `pip freeze`. Kaggle base images and packages change over time; check the active image at run time.
2. Start from an immutable copy of E0 `models/chicken.pt` (SHA recorded) for a controlled YOLO11n fine-tuning candidate; keep class ID 0 `chicken`.
3. Train at 640×640 with seed 0, deterministic mode, GPU `device=0`, full clean training set, explicit optimizer and learning rate, validation each epoch, early stopping, periodic checkpoints, and captured configuration/logs.
4. Save to a new Kaggle working/output directory. Never write to or upload over the local E0 paths during training.
5. Support resume from a saved `last.pt` checkpoint and preserve the exact run config used for resumption.

**Exit:** an E1 best/last checkpoint, run metadata, validation curves, class map, split manifest, environment lock/freeze, and SHA-256 manifest are retained.

## Gate 3 — Independent E0/E1 evaluation

1. Evaluate E0 and E1 against the same frozen independent test images and annotations with the same metric implementation and inference settings.
2. Record precision, recall, mAP@50, mAP@50–95, count MAE, count bias (prediction minus ground truth), dense-scene results (define density threshold), small-object results (define area threshold at 640 input), and latency (hardware, warm-up, timing boundary and batch size).
3. Run Ultralytics PyTorch validation and the app's ONNX inference evaluator separately; compare like-for-like metrics and report any preprocessing/NMS differences. Use E1's exported ONNX for app-path acceptance.
4. Include per-density, per-size, and per-camera/farm results where sample size supports them. Document uncertainty and empty-label semantics.

**Exit:** E0/E1 comparison is reproducible, test data was not used for training or checkpoint selection, and the complete metrics table includes limitations.

## Gate 4 — ONNX packaging and compatibility

1. Export from the selected E1 `.pt` at fixed 640×640, batch 1, opset 12, static dimensions, `simplify=False`, and without embedded NMS.
2. Verify ONNX input/output names, shapes, types, class-name metadata, and raw YOLO output layout against the current `OnnxDetector` adapter.
3. Verify PyTorch/ONNX parity on representative test frames, especially dense scenes, small chicks, non-square inputs, and empty frames.
4. Compute separate SHA-256 checksums for `.pt`, `.onnx`, evaluation data/split manifest, and config.
5. Store E1 separately from E0. Promote only after an explicit review; local loader paths can be switched later as a separate authorized integration task.

**Exit:** E1 meets the verified app tensor contract, parity and smoke checks pass, hashes/metadata are complete, and E0 remains recoverable.

## Export single source of truth

The current repository has multiple export paths: `tools/export_onnx.py`, an inline export in `tools/train_pipeline.py`, and `.github/workflows/export-onnx.yml`, which runs the export script and pushes a changed ONNX file. Before integration, consolidate export parameters and metadata validation behind one canonical exporter/configuration. Kaggle should invoke that same pinned export path or an identical versioned package. CI should verify artifacts and produce a reviewable candidate; it should not auto-promote/overwrite the verified ONNX artifact without an explicit release step.

## Out of scope until relevant labeled data exists

No training of posture, behavior, disease/health, injury, or mortality classifiers. No automatic clinical decision, treatment recommendation, or confirmed mortality label from a detector output.
