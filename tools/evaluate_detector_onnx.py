"""Compare the preserved E0 and active E1 ONNX detectors on v2 validation.

This is an exploratory, CPU-only evaluation using the app's letterbox/RGB
preprocessing and NMS policy. It never trains or changes model files.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "derived" / "v2_exploratory"
MODELS = ROOT / "models"
OUT_DEFAULT = ROOT / "results" / "e0_e1_v2_validation.json"


def letterbox(image: np.ndarray, size: int = 640):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None]
    return tensor, scale, left, top


def nms(boxes_xywh: np.ndarray, scores: np.ndarray, confidence: float,
        iou: float, max_det: int = 1000):
    keep = scores >= confidence
    boxes, scores = boxes_xywh[keep], scores[keep]
    if not len(boxes):
        return np.empty((0, 4), np.float32), np.empty((0,), np.float32)
    rects = np.column_stack((boxes[:, 0] - boxes[:, 2] / 2,
                             boxes[:, 1] - boxes[:, 3] / 2,
                             boxes[:, 2], boxes[:, 3])).tolist()
    indices = cv2.dnn.NMSBoxes(rects, scores.astype(float).tolist(), confidence, iou)
    if len(indices) == 0:
        return np.empty((0, 4), np.float32), np.empty((0,), np.float32)
    indices = np.asarray(indices).reshape(-1)[:max_det]
    selected = boxes[indices]
    xyxy = np.column_stack((selected[:, 0] - selected[:, 2] / 2,
                            selected[:, 1] - selected[:, 3] / 2,
                            selected[:, 0] + selected[:, 2] / 2,
                            selected[:, 1] + selected[:, 3] / 2))
    return xyxy.astype(np.float32), scores[indices].astype(np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2] - a[:, 0], 0) * np.maximum(a[:, 3] - a[:, 1], 0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def average_precision(predictions: list[dict], ground_truth: list[np.ndarray], threshold: float) -> float:
    n_gt = sum(len(x) for x in ground_truth)
    if not n_gt:
        return float("nan")
    all_pred = [(float(score), image_idx, box)
                for image_idx, pred in enumerate(predictions)
                for box, score in zip(pred["boxes"], pred["scores"])]
    all_pred.sort(key=lambda x: x[0], reverse=True)
    matched = [set() for _ in ground_truth]
    tp = np.zeros(len(all_pred), dtype=np.float64)
    fp = np.zeros(len(all_pred), dtype=np.float64)
    for k, (_, image_idx, box) in enumerate(all_pred):
        gt = ground_truth[image_idx]
        if not len(gt):
            fp[k] = 1
            continue
        overlaps = iou_matrix(np.asarray(box, dtype=np.float32)[None, :], gt)[0]
        order = np.argsort(overlaps)[::-1]
        match = next((int(j) for j in order if overlaps[j] >= threshold and j not in matched[image_idx]), None)
        if match is None:
            fp[k] = 1
        else:
            tp[k] = 1
            matched[image_idx].add(match)
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(grid, mrec, mpre)))


def evaluate(name: str, model_path: Path, rows: list[dict[str, str]]) -> dict:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    if inp.shape != [1, 3, 640, 640]:
        raise ValueError(f"{name} has unexpected input contract: {inp.shape}")
    out_meta = session.get_outputs()[0]
    if out_meta.shape != [1, 5, 8400]:
        raise ValueError(f"{name} has unexpected output contract: {out_meta.shape}")
    high_recall_preds, operational_preds, gt_boxes = [], [], []
    counts_gt, counts_pred, latencies, small_total, small_found = [], [], [], 0, 0
    dense_indices = []
    for i, row in enumerate(rows):
        image_path = DATA / row["image_path"]
        label_path = DATA / row["label_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Image decode failed: {image_path}")
        h, w = image.shape[:2]
        gt_norm = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, xc, yc, bw, bh = map(float, line.split())
            if int(cls) != 0:
                raise ValueError(f"Unexpected class {cls} in {label_path}")
            gt_norm.append([(xc - bw / 2) * w, (yc - bh / 2) * h,
                            (xc + bw / 2) * w, (yc + bh / 2) * h])
        gt = np.asarray(gt_norm, dtype=np.float32).reshape(-1, 4)
        gt_boxes.append(gt)
        counts_gt.append(len(gt))
        small_mask = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) <= 32 * 32) if len(gt) else np.zeros(0, bool)
        small_total += int(small_mask.sum())
        if len(gt) >= 100:
            dense_indices.append(i)
        start = time.perf_counter()
        tensor, scale, left, top = letterbox(image)
        raw = session.run([out_meta.name], {inp.name: tensor})[0][0].T
        xywh = raw[:, :4]
        scores = raw[:, 4]
        # Operational metric and latency use the app's configured conf/IoU/max_det.
        ops_boxes, ops_scores = nms(xywh, scores, confidence=0.40, iou=0.50, max_det=1000)
        if len(ops_boxes):
            ops_boxes[:, [0, 2]] = (ops_boxes[:, [0, 2]] - left) / scale
            ops_boxes[:, [1, 3]] = (ops_boxes[:, [1, 3]] - top) / scale
        latencies.append((time.perf_counter() - start) * 1000)
        # Evaluate AP at the standard low score threshold and validation NMS.
        boxes, confs = nms(xywh, scores, confidence=0.001, iou=0.7)
        if len(boxes):
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale
        high_recall_preds.append({"boxes": boxes, "scores": confs})
        operational_preds.append({"boxes": ops_boxes, "scores": ops_scores})
        counts_pred.append(len(ops_boxes))
        if len(gt) and small_mask.any() and len(ops_boxes):
            overlaps = iou_matrix(ops_boxes, gt)
            used = set()
            for gt_idx in np.flatnonzero(small_mask):
                order = np.argsort(overlaps[:, gt_idx])[::-1]
                match = next((int(j) for j in order if overlaps[j, gt_idx] >= 0.5 and j not in used), None)
                if match is not None:
                    small_found += 1
                    used.add(match)

    iou_thresholds = np.arange(0.50, 0.951, 0.05)
    aps = {f"{x:.2f}": average_precision(high_recall_preds, gt_boxes, float(x)) for x in iou_thresholds}
    op_tp = op_fp = op_fn = 0
    for pred, gt in zip(operational_preds, gt_boxes):
        overlaps = iou_matrix(pred["boxes"], gt)
        matched_pred, matched_gt = set(), set()
        if overlaps.size:
            candidates = sorted(((float(overlaps[a, b]), a, b)
                                 for a in range(overlaps.shape[0])
                                 for b in range(overlaps.shape[1]) if overlaps[a, b] >= 0.5), reverse=True)
            for _, a, b in candidates:
                if a not in matched_pred and b not in matched_gt:
                    matched_pred.add(a); matched_gt.add(b)
        op_tp += len(matched_pred)
        op_fp += len(pred["boxes"]) - len(matched_pred)
        op_fn += len(gt) - len(matched_gt)
    dense_count_mae = float(np.mean([abs(counts_pred[i] - counts_gt[i]) for i in dense_indices])) if dense_indices else None
    dense_bias = float(np.mean([counts_pred[i] - counts_gt[i] for i in dense_indices])) if dense_indices else None
    return {
        "model": name, "weights": str(model_path), "images": len(rows),
        "ground_truth_boxes": int(sum(counts_gt)),
        "mAP50": aps["0.50"], "mAP50_95": float(np.mean(list(aps.values()))),
        "AP_by_IoU": aps,
        "operational_confidence": 0.40, "operational_nms_iou": 0.50, "max_det": 1000,
        "operational_precision": op_tp / max(op_tp + op_fp, 1),
        "operational_recall": op_tp / max(op_tp + op_fn, 1),
        "operational_count_MAE": float(np.mean(np.abs(np.asarray(counts_pred) - np.asarray(counts_gt)))),
        "operational_count_bias_pred_minus_gt": float(np.mean(np.asarray(counts_pred) - np.asarray(counts_gt))),
        "dense_scene_definition_gt_boxes_at_least": 100,
        "dense_scene_images": len(dense_indices), "dense_count_MAE": dense_count_mae, "dense_count_bias": dense_bias,
        "small_object_definition_area_pixels_at_most": 32 * 32,
        "small_object_gt_boxes": small_total,
        "small_object_recall_at_iou_0_5_operational_threshold": small_found / max(small_total, 1),
        "mean_preprocess_inference_nms_latency_ms": float(np.mean(latencies)),
        "median_preprocess_inference_nms_latency_ms": float(np.median(latencies)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["split"] == "validation"]
    if len(rows) != 351 or any(r["source_split"] == "test" for r in rows):
        raise SystemExit("Expected exactly 351 approved validation rows with no source-test data")
    results = [
        evaluate("E0", MODELS / "chicken_e0.onnx", rows),
        evaluate("E1_YOLO11s", MODELS / "chicken.onnx", rows),
    ]
    output = {
        "evaluation_set": str(DATA / "manifest.csv"),
        "evaluation_images": len(rows),
        "status": "fresh local inference; exploratory validation only",
        "independence_warning": "This exact 351-image validation set is also the validation set recorded in the supplied E1 Kaggle split and was used for training-time validation/model selection. Scores are not independent generalization estimates.",
        "protocol": {
            "backend": "ONNX Runtime CPU", "preprocessing": "PoultryGuard BGR->RGB float32/255, 640 square letterbox, pad 114",
            "AP_NMS": {"confidence": 0.001, "iou": 0.7, "max_det": 1000},
            "operational_metrics": {"confidence": 0.4, "iou": 0.5, "max_det": 1000},
            "latency_includes": "letterbox, ONNX session inference, NMS; excludes image disk decode",
        },
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
