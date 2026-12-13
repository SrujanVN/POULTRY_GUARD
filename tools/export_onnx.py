"""Export the active YOLO11s activity model to ONNX.

Used by the GitHub Actions workflow (.github/workflows/export-onnx.yml) to keep
the deployed ONNX model in sync with the trained PyTorch weights, and runnable
locally the same way:

    python tools/export_onnx.py
"""
from __future__ import annotations
import os
import sys
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# chdir + relative path avoids ultralytics stripping apostrophes from the weight
# path on Windows (harmless on Linux CI).
os.chdir(ROOT)

SRC = Path("models/chicken_activity_e1.pt")
DEST = Path("models/chicken_activity_e1.onnx")
if not SRC.exists():
    print(f"{SRC} not found — nothing to export.")
    sys.exit(0)

import onnx
import ultralytics
from ultralytics import YOLO

model = YOLO(str(SRC))
expected_names = {0: "eat-drink", 1: "moving", 2: "rest"}
if {int(k): str(v) for k, v in model.names.items()} != expected_names:
    raise SystemExit(f"Unexpected model classes: {model.names!r}; expected {expected_names!r}")
model.export(
    format="onnx", imgsz=640, opset=12, dynamic=False, simplify=False,
)
if not DEST.exists():
    raise SystemExit(f"Export did not create expected artifact: {DEST}")

onnx_model = onnx.load(str(DEST))
onnx.checker.check_model(onnx_model)
input_shape = tuple(dim.dim_value for dim in onnx_model.graph.input[0].type.tensor_type.shape.dim)
output_shape = tuple(dim.dim_value for dim in onnx_model.graph.output[0].type.tensor_type.shape.dim)
if input_shape != (1, 3, 640, 640) or output_shape != (1, 7, 8400):
    raise SystemExit(f"Unexpected ONNX contract: input={input_shape}, output={output_shape}")

metadata_path = Path("models/chicken_activity_e1_metadata.json")
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    metadata["sha256"] = {"pytorch": digest(SRC), "onnx": digest(DEST)}
    metadata["class_names"] = {str(k): str(v) for k, v in model.names.items()}
    metadata["export"] = {
        "ultralytics_version": ultralytics.__version__,
        "onnx_version": onnx.__version__,
        "opset": 12,
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
print(f"Exported {DEST}")
