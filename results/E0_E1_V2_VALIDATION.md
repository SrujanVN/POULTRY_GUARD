# E0 vs E1 local validation comparison

**Status:** Fresh local inference completed. Exploratory only; this is not an independent evaluation.

## Evaluation setup

- Dataset: `datasets/derived/v2_exploratory/manifest.csv`, 351 validation images and 14,572 labeled chickens.
- E0: preserved baseline `models/chicken_e0.onnx`.
- E1: active YOLO11s `models/chicken.onnx`.
- Same ONNX Runtime CPU path and preprocessing for both: BGR image decode, 640 square letterbox with pad value 114, BGR-to-RGB, float32 in `[0,1]`, NCHW.
- Operational metrics use confidence 0.40, NMS IoU 0.50, and max detections 1,000. AP uses confidence 0.001 and NMS IoU 0.70.
- Full per-IoU scores, exact hashes/paths, and per-image derived values are recorded in `results/e0_e1_v2_validation.json`.

## Results

| Metric | E0 | E1 YOLO11s |
|---|---:|---:|
| Precision (operational) | 0.9370 | 0.9495 |
| Recall (operational) | 0.9142 | 0.9532 |
| mAP@50 | 0.9484 | 0.9709 |
| mAP@50–95 | 0.6372 | 0.6731 |
| Count MAE (chickens/image) | 2.835 | 1.786 |
| Count bias (prediction − ground truth) | −1.011 | +0.162 |
| Dense scene count MAE (51 images, ≥100 GT boxes) | 10.294 | 6.137 |
| Dense scene count bias | −3.314 | +1.784 |
| Small-object recall (36 GT boxes, area ≤1,024 px²) | 0.0833 | 0.2778 |
| Mean preprocess + inference + NMS latency | 110.5 ms | 204.9 ms |
| Median preprocess + inference + NMS latency | 87.3 ms | 183.2 ms |

On this set, E1 improves AP, operational precision/recall, overall count MAE, dense-scene count MAE, and the measured small-object recall. Its measured CPU latency is about 1.85× E0. The small-object subset has only 36 labeled instances, so that recall estimate is especially unstable. Latency is a single local CPU run and should not be treated as a deployment benchmark.

## Evaluation limitation

The supplied E1 training split uses these same 351 images as its validation partition, and that partition was used for training-time validation/model selection. Therefore these fresh inference scores are reproducible comparisons on a shared set, but are **not an independent estimate of generalization**. The archive's reported test scores are not reproduced here and are not used as if they were fresh results. A formally defensible E0-versus-E1 comparison still needs an independently collected, annotated external test set that neither model used during training or selection.

No model weights were changed and no training was run.
