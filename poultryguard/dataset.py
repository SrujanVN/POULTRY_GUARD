"""Curated, traceable export of human-reviewed posture examples."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import config


def _valid_image(path: Path) -> bool:
    try:
        import cv2
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)
        return bool(data.size and cv2.imdecode(data, cv2.IMREAD_COLOR) is not None)
    except (OSError, ValueError):
        return False


def export_curated(cases: list[dict], out_dir: str | Path | None = None) -> dict:
    """Export only samples with a human-reviewed posture and traceable case.

    AI posture is kept as a prediction field. The exported class label is
    always the separate ``reviewed_posture`` value recorded by an authorized
    human reviewer. Mortality confirmation remains a separate metadata field.
    """
    out = Path(out_dir or config.DATASET_EXPORT_DIR)
    images_dir, labels_dir, metadata_dir = (out / "images", out / "labels", out / "metadata")
    for directory in (images_dir, labels_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_samples: list[dict] = []
    by_key: dict[tuple[str, str], dict] = {}
    invalid: list[dict] = []
    for case in cases:
        label = case.get("reviewed_posture")
        reviewer = case.get("posture_reviewed_by")
        source = Path(case["snapshot_path"]) if case.get("snapshot_path") else None
        cid = case.get("id")
        if not cid or label not in config.POSTURE_LABELS or not reviewer or not source or not source.is_file():
            invalid.append({"case_id": cid, "reason": "missing_case_label_reviewer_or_image"})
            continue
        if not _valid_image(source):
            invalid.append({"case_id": cid, "reason": "invalid_image"})
            continue
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        key = (digest, label)
        if key in by_key:
            by_key[key]["source_case_ids"].append(cid)
            continue

        sample_id = f"case_{cid}_{digest[:12]}"
        image_name = f"{sample_id}{source.suffix.lower() or '.jpg'}"
        label_name = f"{sample_id}.txt"
        shutil.copy2(source, images_dir / image_name)
        (labels_dir / label_name).write_text(label + "\n", encoding="utf-8")
        row = {
            "sample_id": sample_id,
            "image": f"images/{image_name}",
            "label_file": f"labels/{label_name}",
            "reviewed_posture": label,
            "ai_posture_prediction": case.get("posture") or "unknown",
            "ai_score": case.get("score"),
            "mortality_review_state": case.get("review_state", "pending"),
            "mortality_confirmed": case.get("review_state") == "confirmed_mortality",
            "case_id": cid,
            "source_sha256": digest,
            "reviewed_by": reviewer,
            "reviewed_at": case.get("posture_reviewed_at"),
            "farm_id": case.get("farm_id"),
            "house_id": case.get("house_id"),
            "camera_id": case.get("camera_id"),
            "zone": case.get("zone"),
            "age_days": case.get("age_days"),
            "detected_time": case.get("detected_time"),
            "source_case_ids": [cid],
        }
        (metadata_dir / f"{sample_id}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        by_key[key] = row

    rows = list(by_key.values())
    # Refresh each exported sample's metadata after duplicate-case aggregation.
    for row in rows:
        (metadata_dir / f"{row['sample_id']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    columns = list(rows[0].keys()) if rows else [
        "sample_id", "image", "label_file", "reviewed_posture", "ai_posture_prediction",
        "ai_score", "mortality_review_state", "mortality_confirmed", "case_id",
        "source_sha256", "reviewed_by", "reviewed_at", "farm_id", "house_id",
        "camera_id", "zone", "age_days", "detected_time", "source_case_ids",
    ]
    with (out / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "source_case_ids": json.dumps(row["source_case_ids"]),
                             "mortality_confirmed": str(row["mortality_confirmed"]).lower()})
    (out / "classes.txt").write_text("\n".join(config.POSTURE_LABELS) + "\n", encoding="utf-8")
    class_counts = Counter(row["reviewed_posture"] for row in rows)
    manifest = {
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_source": "human reviewed posture; AI prediction is separate metadata",
        "sample_count": len(rows),
        "invalid_or_unreviewed_count": len(invalid),
        "duplicate_case_count": sum(max(0, len(r["source_case_ids"]) - 1) for r in rows),
        "class_distribution": {name: class_counts.get(name, 0) for name in config.POSTURE_LABELS},
        "samples": rows,
        "excluded": invalid,
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
