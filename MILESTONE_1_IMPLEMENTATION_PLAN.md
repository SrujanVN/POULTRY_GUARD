# Milestone 1 Plan — Reliable Chicken Detection Training

**Status:** plan only; implementation/training has not started.  
**Objective:** produce a reproducible YOLO11n chicken detector candidate (E1) and compare it with immutable E0 using identical, independent test data and the app-compatible ONNX path.

## Decision and release gates

Do not start E1 training until the split/leakage gate is met. The existing GEL test split contains an exact train duplicate and 158 date-camera groups overlap train. It is not an independent test. Collect a fresh external test set or obtain source provenance sufficient to construct an untouched set for both E0 and E1. Keep the existing test results below labelled provisional.

| Gate | Required evidence | Stop condition |
|---|---|---|
| G0: immutable E0 | Model hashes, architecture/metadata, environment and baseline metrics recorded | Any candidate operation changes E0 artifacts |
| G1: data integrity | Source-group manifest; no verified duplicate/source group across train/val/test; annotation audit | Parent lineage unavailable and no fresh independent test agreed |
| G2: E1 run | Frozen config, seed, Kaggle image/GPU/versions, logs, checkpoints, validation only for selection | Test set used to tune or resume config not recorded |
| G3: evaluation | E0 and E1 evaluated identically on same independent test; full metrics and limitations | Test contamination or evaluator/preprocessing differ without disclosure |
| G4: artifact compatibility | E1 ONNX contract, PyTorch/ONNX parity, checksum, smoke record | ONNX shape/decoder mismatch or E0 replaced |

## E0 artifact record

| Artifact | Size | SHA-256 | Evaluation availability |
|---|---:|---|---|
| `models/chicken.pt` | 5,487,002 bytes | `0c315bda6aa3af6075b65d678c06d934115f4af9e2764242db2f4996c38f5517` | Not evaluated in this local environment: `.venv312` lacks PyTorch and Ultralytics. |
| `models/chicken.onnx` | 10,623,795 bytes | `4e83e111fe4201c062259fec2ff0dc2d9b0d3383991877cf96025ad842bc476d` | Evaluated through current app `OnnxDetector`, CPU provider, ONNX Runtime 1.32.0. |

`models/train/chicken/weights/best.pt` matches the E0 `.pt` SHA-256. E0 model name/classes from ONNX metadata are YOLO11n / class 0 `chicken`. Do not change these files in Milestone 1.

## Fresh E0 ONNX evaluation performed

Evaluation used all 259 images / 9,277 boxes in `datasets/broiler-chicken-hh3fw/test`, current `poultryguard.detector_onnx.OnnxDetector`, static ONNX preprocessing, and the ONNX CPU provider. The test set is contaminated, so these are **diagnostic provisional values, not independent/generalization claims**. No values were copied from `results/VALIDATION.md` or `results/ablation.json`.

| Metric | Fresh result | Definition / limits |
|---|---:|---|
| Precision | 0.9537 | Confidence ≥0.40; adapter NMS IoU 0.50; one-to-one match IoU ≥0.50; micro over all test boxes. |
| Recall | 0.9449 | Same operating point/matching as precision. |
| mAP@50 | 0.9698 | Locally calculated continuous all-point AP from adapter predictions; candidate score floor 0.001; adapter NMS IoU 0.50; max 300 boxes/image. Not Ultralytics official validation output. |
| mAP@50–95 | 0.6542 | Arithmetic mean of custom AP at IoU thresholds 0.50–0.95 in 0.05 increments; same candidate floor/NMS/cap. |
| Count MAE | 1.8031 birds/image | Confidence ≥0.40, adapter NMS IoU 0.50, max 300; all 259 images. |
| Count bias | −0.3282 birds/image | Mean(predicted count − GT count); negative means undercount. |
| Dense-scene count MAE | 3.2256 birds/image | GT count ≥20; 133 images. Dense bias is −0.6391 birds/image. |
| Small-object recall | 0.7451 (763/1,024) | GT box area <32×32 pixels after 640×640 resize; confidence ≥0.40; IoU ≥0.50; one-to-one matching. This is a declared project metric, not a standard YOLO `small` metric. |
| ONNX inference latency | mean 94.88 ms, median 85.37 ms, p95 145.22 ms; 10.54 images/s | CPU ONNX adapter at confidence .40/IoU .50, 3 warm-ups, 259 frames, image disk decode excluded. Windows 11, 12 logical CPUs; CPU model not captured. Not a GPU or edge-device benchmark. |

The E0 ONNX IO is confirmed as `images [1,3,640,640] float32` and `output0 [1,5,8400] float32`, class metadata `{0:'chicken'}`. The run used single-class postprocessing in `detector_onnx.py`; full reproduction details and dataset contamination are in `ROADMAP_VERIFICATION.md` and `DATASET_LEAKAGE_AUDIT.md`.

### E0 reproduction recipe

Use Python 3.12, install the runtime requirements, set backend explicitly to ONNX, preserve the original test images/labels, and record package versions/hashes:

1. Instantiate `OnnxDetector(Settings(conf=0.40, iou=0.50), "models/chicken.onnx")`.
2. Warm up on three test images; then time each image separately around `detect(frame)` only (exclude file read/decode), using `perf_counter`.
3. For operating-point precision/recall/count, use the adapter at conf .40/NMS .50 and match predicted/GT boxes one-to-one at IoU .50.
4. For AP, run with candidate score floor .001, NMS .50, max 300. Compute one-class continuous precision-envelope AP at IoU .50 and .50:.05:.95; disclose that it is a custom evaluator and retain its exact source/version/hash for future E0/E1 comparison.
5. Define count bias as `mean(predicted_count - ground_truth_count)`, dense as GT≥20, and small as 640-resized GT area <1,024 pixels. Save per-image predictions/metrics to an evaluation artifact outside the original dataset.
6. Re-run after acquiring an uncontaminated held-out test set. The current figures must not be used as independent acceptance evidence.

The `.pt` E0 was not executable in the available local Python environments. Once Kaggle has the training stack, also run Ultralytics validation on E0 `.pt`; keep those official metrics separate from the custom app-compatible evaluator. For final E0/E1 comparison, pass both models through the same ONNX adapter evaluator on the same frozen test and include PyTorch results only as additional diagnostics.

## Dataset prerequisite and split protocol

1. Keep `datasets/broiler-chicken-hh3fw/` read-only. Generate any verified split manifest and derived data under Kaggle `/kaggle/working`.
2. Use original source IDs from Roboflow/media if recoverable. Otherwise conservatively group by date + camera, then union verified duplicate/perceptual-parent groups and session/video identifiers. The current filename proxy has only date/camera and no farm/house ID.
3. Remove the confirmed duplicate from any future independent evaluation copy after verifying the label conflict; do not silently edit the original or choose one annotation without adjudication.
4. Check pHash ≤4 candidates with original media/contact sheets and stronger aligned-image checks. Keep related images in one split even if transformed.
5. Assign groups, not images, to train and validation. Keep test independent from both E0 and E1. Because E0 was trained using the old train split, a new test drawn from that old train split is not a fair E0 test. Prefer fresh external footage.
6. Before training, revalidate image/label pairing, empty-label meaning, box bounds, per-class/density/size distributions and split group intersection; save a split manifest and SHA-256.

The existing dataset is one-class detection only. Do not use it to train posture, health, mortality, injury or behavior classifiers.

## E1 Kaggle training configuration proposal

Use a Kaggle notebook with Python 3.12, GPU enabled and GPU type captured at runtime. Kaggle states its notebook images and preinstalled packages change over time, so assert Python version and log `pip freeze`, `torch.__version__`, CUDA availability/version, `ultralytics.__version__`, GPU name, dataset/split hashes and full training args ([Kaggle notebook environment](https://www.kaggle.com/docs/notebooks)). PyTorch's current install guidance lists Python 3.9–3.12 as recommended; verify exact wheel compatibility against the active Kaggle image at notebook start ([PyTorch install selector](https://docs.pytorch.org/get-started/locally/)).

### Starting point and values

| Parameter | Proposed E1 value | Reason |
|---|---|---|
| Initialization | Immutable copy of E0 `models/chicken.pt` | Tests incremental improvement of the deployed detector, rather than adding a new architecture or conflating a scratch baseline. Record source SHA. |
| Task/classes | YOLO detection, `nc=1`, `names=['chicken']` | Exactly matches the current application allowlist/output contract. |
| Image size | 640 | Matches the static ONNX input and deployment resolution; reduces scale mismatch versus old 512 training. |
| GPU | `device=0` | Explicit CUDA GPU path; fail preflight if Kaggle exposes no CUDA device. |
| Batch | 16 | Small YOLO11n baseline history used 16; practical initial GPU batch. If OOM, lower to 8 and record the change; do not silently auto-select. |
| Epoch cap / early stopping | `epochs=50`, `patience=10` | 50 is a cap, not a requirement to run all epochs; 640 increases compute over old 512. Stop when group-validation fitness fails to improve for 10 epochs. Inspect train/val curves for overfit. |
| Seed | `seed=0`, `deterministic=True` | Matches the recorded E0 training seed and provides deterministic control where the stack/hardware permits. Report any residual nondeterminism. |
| Optimizer | `AdamW`, `lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005` | Conservative fine-tuning from an already trained E0 checkpoint; explicit values avoid `optimizer=auto` changing selection between Ultralytics releases. This is a justified starting configuration, not a claimed optimum. |
| Warmup/schedule | `warmup_epochs=3`, `cos_lr=True` | Stabilizes transfer fine-tuning and provides a deterministic decay schedule over the configured epoch cap. |
| Data fraction | `fraction=1.0` | Use all clean, group-assigned training examples; old `.6` was CPU-run throughput reduction. |
| Augmentation | Start with Ultralytics documented defaults, set `close_mosaic=10`, log all augmentation values | Limits late-epoch mosaic mismatch; do not layer unknown Roboflow augmented siblings across splits. If dataset already has augmented copies, verify lineage first. |
| Validation | `val=True`, `split=val` / explicit group YAML | Validate each epoch; validation selects checkpoint and early stopping only. Never use test in training. |
| Workers/cache | `workers=4`, `cache=False` | Kaggle GPU docs describe 4 CPU cores for listed GPU instances; avoid memory caching assumptions. Confirm actual runtime. |
| Checkpoints | Always retain `best.pt` and `last.pt`; `save_period=5` | Provides best model and periodic resume recovery within ephemeral sessions. Export all run artifacts at session end. |
| Output | `/kaggle/working/poultryguard_E1/yolo11n_640_seed0`, `exist_ok=False` | Keep E1 isolated, prevent accidental run overwrite, and preserve E0. |

Suggested Ultralytics call (requires a verified, group-clean YAML and immutable E0 copy):

```python
from ultralytics import YOLO

model = YOLO("/kaggle/input/poultryguard-e0/chicken.pt")
train_result = model.train(
    task="detect",
    data="/kaggle/working/data_grouped.yaml",
    imgsz=640,
    epochs=50,
    patience=10,
    batch=16,
    device=0,
    workers=4,
    seed=0,
    deterministic=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3,
    cos_lr=True,
    fraction=1.0,
    close_mosaic=10,
    val=True,
    save=True,
    save_period=5,
    project="/kaggle/working/poultryguard_E1",
    name="yolo11n_640_seed0",
    exist_ok=False,
)
```

Before running, assert GPU and Python/library versions, and assert that E0 source hash equals the recorded E0 hash. Resume only from the same run's `last.pt` with `YOLO(last_checkpoint).train(resume=True)` and preserve the original args/split hash; do not change data or hyperparameters mid-resume. Do not write E1 to the local project or overwrite either E0 path.

## Evaluation and export deliverables from Kaggle

- E1 `.pt` best and last, training logs/curves, complete resolved args, split manifest, class names, runtime environment and GPU metadata.
- SHA-256 for E0 source, E1 `.pt`, independent test manifest/images/labels, and E1 `.onnx`.
- Evaluation JSON/Markdown containing E0 and E1 on same independent set and identical metric code/settings: precision, recall, mAP@50, mAP@50–95, count MAE/bias, dense metrics (GT≥20), small recall (640 area threshold <32²), latency on stated hardware; confidence intervals/bootstrap at image or source-group level.
- PyTorch native metrics and app-compatible ONNX metrics reported separately. Preserve per-image predictions to audit count bias and errors.
- ONNX export at 640, opset 12, `dynamic=False`, `simplify=False`, no embedded NMS. Verify `images [1,3,640,640] float32`, `output0 [1,5,8400] float32` for this one-class model, class metadata `{0:'chicken'}`, preprocessing, NMS and coordinate restoration. If shape differs, stop and request an adapter review.
- PyTorch/ONNX parity set: dense, small-chick, varied aspect-ratio, empty and exact-duplicate/label-review cases.
- No application integration or replacement during this milestone. E1 artifacts remain named separately until explicit promotion approval.

## Export workflow and single source of truth

Current competing paths are `tools/export_onnx.py`, inline export logic in `tools/train_pipeline.py`, and `.github/workflows/export-onnx.yml`. The CI workflow runs when `models/chicken.pt` changes, installs unpinned Ultralytics/ONNX, exports, and commits/pushes a changed `models/chicken.onnx` with write permission. That can replace the verified artifact automatically.

Before promotion, choose one canonical exporter and exact pinned export configuration used by Kaggle and CI. CI should validate input/output contract and hashes and publish a reviewable candidate artifact. Do not let a workflow auto-commit an unreviewed export over E0; promotion should be explicit and reversible.

## Approval boundary

This is the executable training plan. No notebook, training, application code, dataset split, or model file has been created or changed. Stop here for user review before implementation begins.
