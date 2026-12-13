"""Server-side Roboflow Serverless inference helpers.

The API key is read from ``ROBOFLOW_API_KEY`` at call time and is never sent
back to the caller or written to disk by this module.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROBOFLOW_API_URL = "https://serverless.roboflow.com"
MODELS = {
    "PoultryGuard Bird Detector":
        "bird-detection-and-tracking-for-healthcare-monitoring-in-poultry/8",
}


def infer(image: str | Path, model_id: str) -> dict[str, Any]:
    """Run one image through an allowed Roboflow model using header auth."""
    if model_id not in MODELS.values():
        raise ValueError("The requested Roboflow model is not configured.")
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set ROBOFLOW_API_KEY in the application server environment.")
    if not Path(image).is_file():
        raise FileNotFoundError("The image for Roboflow inference does not exist.")

    try:
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient
    except ImportError as exc:
        raise RuntimeError("Roboflow support is not installed. Install inference-sdk.") from exc

    client = InferenceHTTPClient(
        api_url=ROBOFLOW_API_URL,
        api_key=api_key,
    ).configure(InferenceConfiguration(api_key_transport="header"))
    try:
        result = client.infer(str(image), model_id=model_id)
    except Exception as exc:
        # SDK/network exception strings may include request details. Keep errors
        # actionable without ever allowing the credential into UI/log output.
        message = str(exc).replace(api_key, "[redacted]")
        raise RuntimeError(f"Roboflow inference failed: {message}") from None
    if not isinstance(result, dict):
        raise RuntimeError("Roboflow returned an unexpected response format.")
    return result


def annotate(image_bgr, result: dict[str, Any]):
    """Draw generic object-detection predictions without assigning health labels."""
    import cv2

    annotated = image_bgr.copy()
    predictions = result.get("predictions", [])
    if not isinstance(predictions, list):
        return annotated, []
    rows = []
    height, width = annotated.shape[:2]
    for item in predictions:
        if not isinstance(item, dict):
            continue
        try:
            cx, cy = float(item["x"]), float(item["y"])
            bw, bh = float(item["width"]), float(item["height"])
        except (KeyError, TypeError, ValueError):
            continue
        x1 = max(0, min(width - 1, int(cx - bw / 2)))
        y1 = max(0, min(height - 1, int(cy - bh / 2)))
        x2 = max(0, min(width - 1, int(cx + bw / 2)))
        y2 = max(0, min(height - 1, int(cy + bh / 2)))
        label = str(item.get("class", "object"))
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(annotated, f"{label} {confidence:.2f}", (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2, cv2.LINE_AA)
        rows.append({"class": label, "confidence": confidence,
                     "x": cx, "y": cy, "width": bw, "height": bh})
    return annotated, rows
