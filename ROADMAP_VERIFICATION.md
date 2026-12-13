# Model Integration Roadmap Verification

**Verified:** 2026-11-20 against the current local checkout.  
**Project root:** `.`

## Roadmap file status

The requested `MODEL_INTEGRATION_ROADMAP.md` was not present in the project, prior handover artifact folder, Downloads, or checked attachments. Per user reply (“create it yourself”), a proposed roadmap was created at the project root. Its header identifies it as newly derived from the user requirements, not a missing original that was independently verified. This report validates the prior four handover reports and the newly drafted roadmap against source.

## Confirmed findings from the prior handover reports

| Claim | Source check | Result |
|---|---|---|
| `app.py` is the Streamlit entry point and caches a `Pipeline` | `app.py:22-30, 90-96` | Confirmed. |
| Detector files are `models/chicken.pt` and `models/chicken.onnx`; `config.MODELS_DIR` is repository `models/` | `poultryguard/config.py:11-26`; `poultryguard/detector.py:37-45,132-153` | Confirmed. The PyTorch fallback points to a machine-specific path outside this repository; root `yolov8n.pt` is not that configured fallback. |
| `auto` selects ONNX only when the ONNX file exists and Ultralytics is absent; otherwise it uses the PyTorch path | `poultryguard/detector.py:132-153` | Confirmed. This means a Kaggle environment with Ultralytics installed will select PyTorch unless `POULTRYGUARD_BACKEND=onnx` is set. |
| Current ONNX graph input/output are `[1,3,640,640]` and `[1,5,8400]` | Re-read graph using ONNX Runtime 1.32.0 | Confirmed: input `images`, float32; output `output0`, float32; metadata class 0 is `chicken`. |
| ONNX preprocessing is 640 letterbox, value 114, BGR→RGB, float `/255`, NCHW; output scores are decoded as xywh plus class score | `poultryguard/detector_onnx.py:18-29,30-53,54-94` | Confirmed for this model. The static graph shape—not the Streamlit image-size slider—sets ONNX inference size. |
| ONNX output is raw YOLO output, with NMS performed by OpenCV in the adapter | `poultryguard/detector_onnx.py:60-84` and graph metadata (`end2end=False`) | Confirmed for the current export. Adapter thresholds at configured confidence, invokes `cv2.dnn.NMSBoxes`, and truncates to 300 detections. |
| Current class is single-class chicken and detector filters names through allowlists | `poultryguard/config.py:36-39`; `poultryguard/detector.py:81-105`; `poultryguard/detector_onnx.py:85-94` | Confirmed. Live allowlist is chicken/broiler/hen/bird; dead allowlist is dead/dead_chicken/mortality. Other class names can be filtered out. |
| Defaults include conf .40, IoU .50, image size 640 | `poultryguard/config.py:31-40`; `app.py:128-130` sidebar values | Confirmed. PyTorch receives runtime `imgsz`; ONNX uses static model size 640. |
| ByteTrack is used, temporary IDs feed centroid behavior, and FPS/clip rate are different notions | `poultryguard/pipeline.py:51-59,82-183`; `poultryguard/config.py:43-53` | Confirmed. Assumed tracker/clip rate is 15 FPS; `FrameResult.fps` is inverse `process_frame` wall time, not capture/display FPS. |
| Posture and mortality behavior are heuristic/rule-based, not trained neural networks | `poultryguard/posture.py:31-96`; `poultryguard/behavior.py:18-102`; `poultryguard/mortality.py:17-70` | Confirmed. The posture model backend only records a path; `_model` is never loaded and `_predict_model` raises. Mortality uses rules and treats a recognized `dead` class as immediate suspicion, not confirmation. |
| Runtime environment lacks PyTorch/Ultralytics and the checked local ONNX runtime works | `.venv312` imports and package metadata | Confirmed at this inspection: Python 3.12.10; Streamlit 1.67.0; ONNX Runtime 1.32.0; Supervision 0.30.9; OpenCV headless 5.1.0.95; NumPy 2.2.6; pandas 3.1.1. `torch`, `ultralytics`, `onnx`, TensorFlow/Keras were absent. `.venv` is Python 3.13.2 and not a usable app/training environment. |

## Incorrect, outdated, or incomplete statements in prior reports

1. **Test independence was not demonstrated.** The earlier dataset requirements described a held-out test and recommended group splitting, but no leakage audit had been run. Source audit now finds one exact train/test image duplicate and 158 shared date-camera groups across train/test. The existing test cannot be called independent.
2. **Prior historical metrics are not a fresh E0 evaluation.** `results/VALIDATION.md` contains an absolute path from another checkout and the old ablation reports a different sample count. The new ONNX evaluation below is freshly computed and custom; it is also provisional due contamination.
3. **No stable original-image/augmentation lineage exists in the checked export.** The Roboflow README says three augmented versions per source image, but its augmentation list is blank and there is no parent-ID manifest. Repeated stems alone missed the exact duplicate because it has two different filename patterns.
4. **The prior ONNX integration spec is accurate for the active one-class model but should not be generalized to arbitrary YOLO exports.** It assumes `[4+C,N]` raw output without objectness, class scores beginning at index 4, metadata-compatible names, fixed 640 input, and no embedded NMS. Different head layout, quantization, NMS-in-graph, names or dimensions will break the adapter.
5. **Model names should be interpreted from both training args and graph metadata.** The current E0 is YOLO11n per training args/ONNX metadata. The auxiliary `models/train/yolov8n` artifacts are a separate comparison run; they are not loaded by the application. Root `yolov8n.pt` is likewise not the configured fallback.
6. **The prior reports did not surface the exact duplicate's label disagreement.** Both copies contain nine boxes, but labels differ; best-match IoUs range about .549–.922. Evaluation quality is further limited by this inconsistent ground truth.

## E0 evaluation performed now (ONNX only)

The `.pt` file could not be loaded because this environment has no PyTorch/Ultralytics. The ONNX file was evaluated on all 259 current test images with the existing adapter and CPU execution provider. Results are **provisional and must not be presented as independent test performance**.

| Measure | Fresh result | Definition |
|---|---:|---|
| Precision | 0.9537 | Score ≥.40; adapter NMS IoU .50; one-to-one match IoU ≥.50. |
| Recall | 0.9449 | Same operating point. |
| mAP@50 | 0.9698 | Custom continuous all-point AP; score floor .001; adapter NMS IoU .50; max 300/image. |
| mAP@50–95 | 0.6542 | Mean custom AP at IoU .50:.05:.95. |
| Count MAE | 1.8031 birds/image | 259 images, score ≥.40. |
| Count bias | −0.3282 birds/image | Mean predicted minus GT count. |
| Dense count MAE / bias | 3.2256 / −0.6391 | GT count ≥20; 133 images. |
| Small-object recall | 763/1,024 = 0.7451 | GT box area <32×32 at the 640 input scale; score ≥.40; IoU ≥.50, one-to-one. |
| Latency | 94.88 ms mean, 85.37 ms median, 145.22 ms p95; 10.54 images/s | ONNX adapter at score .40/NMS .50; 3 warmups; disk decode excluded; CPUExecutionProvider on Windows 11, 12 logical CPUs; CPU model not captured. |

The AP values are **custom adapter-evaluator results**, not Ultralytics official validation metrics; their definition must be fixed and reused for E1. No fresh metrics were obtained for E0 `.pt`. The test contains one exact image shared with train; 158 date-camera groups overlap, and perceptual hash surfaced 56 train-test near-match candidates at Hamming ≤4 (not all visually confirmed). These numbers are diagnostic only until a new independent evaluation set exists.

## Dataset findings verified against source data

- `datasets/broiler-chicken-hh3fw` contains 1,819 train / 520 valid / 259 test images; all 1280×1280; 87,563 YOLO boxes, all class 0. There are 131 empty label files; validate whether they are intended negatives.
- All image/label stems paired; all nonempty labels parse as five fields; class IDs, finite coordinates, positive sizes, normalized bounds pass mechanical checks. This does not prove visual annotation completeness.
- One byte-identical image crosses train/test under two distinct names. Its two annotation files disagree.
- Date-camera filename grouping finds 231 train/valid shared groups, 158 train/test, 129 valid/test; 268 groups occur in more than one split. This is a conservative proxy because farm/house/source-video IDs are absent.
- 64-bit grayscale DCT pHash found 171 cross-split candidate pairs at Hamming distance ≤4 and 930 at ≤8; candidates require visual/feature verification before removal.
- No original-group split should be reconstructed from the outdated absolute-path `data_fixed.yaml`; generate a portable Kaggle YAML under the derived workspace after a split manifest is approved.

## Integration risks and single export source

The app contract is confirmed in `poultryguard/detector_onnx.py:18-94`. The checked CI workflow `.github/workflows/export-onnx.yml:5-46` triggers on `models/chicken.pt`, installs unpinned Ultralytics/ONNX, calls `tools/export_onnx.py`, and commits/pushes a changed `models/chicken.onnx` with `contents: write`. `tools/train_pipeline.py:93-110` also embeds a separate export call. These are multiple export paths with version drift and automated artifact promotion risk.

Before integration, use one canonical, versioned exporter/config for Kaggle and CI. CI should validate and publish a candidate/checksum for review, not auto-replace a verified E0 ONNX artifact. Keep E1 named and stored separately through review.

## Missing information

- Original Roboflow source image IDs, augmentation parents, split-generation procedure, and source video/farm/house identifiers.
- Annotation policy for the 131 empty label files and visual confirmation of box completeness.
- Exact CPU model for latency reproduction and local PyTorch/Ultralytics versions for `.pt` E0 validation/parity.
- A fresh external test set independent of the existing E0 training split.
- A pinned PyTorch/CUDA/Ultralytics/ONNX environment and unified exporter implementation.
- GPU VRAM behavior for selected Kaggle instance; batch 16 must be confirmed at notebook preflight, with documented fallback.

## Required changes before training (plan only)

1. Create or obtain independent, source-grouped test footage and veterinarian-independent chicken-count annotations.
2. Resolve/flag duplicate-image label disagreement; preserve the source and adjudication record rather than silently choosing one.
3. Build a group-disjoint train/validation manifest from source IDs or conservative camera/date/session groups; audit verified pHash parent relations.
4. Freeze E0 hashes and retain separate E1 paths; do not allow CI auto-export to overwrite E0.
5. Pin/log the Python 3.12 Kaggle image and ML/export dependencies; fix one export source of truth.
6. Implement the approved Kaggle notebook only after user approves the plan.

See `MILESTONE_1_IMPLEMENTATION_PLAN.md` for the detailed configuration and gate sequence, `DATASET_LEAKAGE_AUDIT.md` for checks/method, and the newly derived `MODEL_INTEGRATION_ROADMAP.md` for proposed milestone gates.
