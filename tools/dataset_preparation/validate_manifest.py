"""Validate manifest schema and referenced data; write machine-readable findings."""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

try:
    from .common import REQUIRED_COLUMNS, image_size, load_manifest, read_yolo_class_names, sha256_file, yolo_stats, write_csv
except ImportError:  # direct script execution
    from common import REQUIRED_COLUMNS, image_size, load_manifest, read_yolo_class_names, sha256_file, yolo_stats, write_csv

HEX64 = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_SPLITS = {"train", "validation", "external_test", "quarantine"}
ALLOWED_STATUSES = {"annotated", "empty", "needs_review", "adjudicated", "ignore_only", "unlabeled"}
ALLOWED_GROUP_BASES = {"source_video", "recording_session", "augmentation_parent", "roboflow_parent", "date_camera_proxy", "unknown"}


def validate_manifest(manifest: Path, dataset_root: Path, out_dir: Path) -> dict[str, object]:
    columns, rows = load_manifest(manifest)
    errors: list[dict[str, str]] = []
    ambiguous: list[dict[str, str]] = []
    for column in REQUIRED_COLUMNS:
        if column not in columns:
            errors.append({"row": "", "image_id": "", "field": column, "issue": "required column missing"})
    if any(error["field"] in REQUIRED_COLUMNS and error["issue"] == "required column missing" for error in errors):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest_validation.json").write_text('{"valid":false,"rows":0,"errors":[],"ambiguous":[]}', encoding="utf-8")
        return {"valid": False, "rows": 0, "errors": errors, "ambiguous": ambiguous}
    dataset_root = dataset_root.resolve()
    class_names = read_yolo_class_names(dataset_root)
    if not class_names:
        errors.append({"row": "", "image_id": "", "field": "data.yaml", "issue": "class names are missing or unparseable; YOLO class IDs cannot be validated"})
    seen_ids: dict[str, int] = {}
    seen_paths: dict[str, int] = {}
    seen_label_paths: dict[str, int] = {}
    for index, row in enumerate(rows, start=2):
        image_id = row.get("image_id", "")
        for field in REQUIRED_COLUMNS:
            if field not in {"label_path", "label_sha256", "camera_id", "recording_date", "captured_at", "annotation_version"} and not row.get(field, "").strip():
                errors.append({"row": str(index), "image_id": image_id, "field": field, "issue": "required value is blank"})
        for value, seen, field in ((image_id, seen_ids, "image_id"), (os.path.normcase(os.path.normpath(row.get("image_path", ""))), seen_paths, "image_path")):
            if value in seen:
                errors.append({"row": str(index), "image_id": image_id, "field": field, "issue": f"duplicate value; first seen at CSV row {seen}"})
            else:
                seen[value] = index
        if row.get("split") not in ALLOWED_SPLITS:
            errors.append({"row": str(index), "image_id": image_id, "field": "split", "issue": "unknown split value"})
        if row.get("annotation_status") not in ALLOWED_STATUSES:
            errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "unknown annotation status"})
        if row.get("source_group_basis") not in ALLOWED_GROUP_BASES:
            errors.append({"row": str(index), "image_id": image_id, "field": "source_group_basis", "issue": "unknown source-group basis"})
        image_path = (dataset_root / row.get("image_path", "")).resolve()
        image_path_safe = True
        try:
            image_path.relative_to(dataset_root)
        except ValueError:
            errors.append({"row": str(index), "image_id": image_id, "field": "image_path", "issue": "path escapes dataset root"})
            image_path_safe = False
        if image_path_safe and not image_path.is_file():
            errors.append({"row": str(index), "image_id": image_id, "field": "image_path", "issue": "image file missing"})
        elif image_path_safe:
            digest = row.get("image_sha256", "")
            if not HEX64.fullmatch(digest):
                errors.append({"row": str(index), "image_id": image_id, "field": "image_sha256", "issue": "expected 64 lowercase hexadecimal characters"})
            elif sha256_file(image_path) != digest:
                errors.append({"row": str(index), "image_id": image_id, "field": "image_sha256", "issue": "hash mismatch"})
            width, height, problem = image_size(image_path)
            if problem:
                errors.append({"row": str(index), "image_id": image_id, "field": "image_path", "issue": problem})
            for field, actual in (("width", width), ("height", height)):
                try:
                    if int(row.get(field, "")) != actual:
                        errors.append({"row": str(index), "image_id": image_id, "field": field, "issue": f"dimension mismatch: manifest={row.get(field)}, decoded={actual}"})
                except (ValueError, TypeError):
                    errors.append({"row": str(index), "image_id": image_id, "field": field, "issue": "expected integer dimension"})
        label_value = row.get("label_path", "")
        if label_value:
            normalized_label = os.path.normcase(os.path.normpath(label_value))
            if normalized_label in seen_label_paths:
                errors.append({"row": str(index), "image_id": image_id, "field": "label_path", "issue": f"duplicate label path; first seen at CSV row {seen_label_paths[normalized_label]}"})
            else:
                seen_label_paths[normalized_label] = index
        label_path = (dataset_root / label_value).resolve() if label_value else None
        if label_path:
            try:
                label_path.relative_to(dataset_root)
            except ValueError:
                errors.append({"row": str(index), "image_id": image_id, "field": "label_path", "issue": "path escapes dataset root"})
                label_path = None
        if label_path is None or not label_path.is_file():
            if row.get("annotation_status") not in {"unlabeled", "needs_review"}:
                errors.append({"row": str(index), "image_id": image_id, "field": "label_path", "issue": "label missing without explicit unlabeled/needs_review status"})
            if row.get("label_sha256"):
                errors.append({"row": str(index), "image_id": image_id, "field": "label_sha256", "issue": "label hash is present but the label file is missing"})
        else:
            label_hash = row.get("label_sha256", "")
            if not HEX64.fullmatch(label_hash):
                errors.append({"row": str(index), "image_id": image_id, "field": "label_sha256", "issue": "expected 64 lowercase hexadecimal characters"})
            elif sha256_file(label_path) != label_hash:
                errors.append({"row": str(index), "image_id": image_id, "field": "label_sha256", "issue": "hash mismatch"})
            label_boxes, label_classes, label_issues = yolo_stats(label_path)
            errors.extend({"row": str(index), "image_id": image_id, "field": "label_path", "issue": problem} for problem in label_issues)
            if class_names:
                for class_id in label_classes:
                    if not class_id.isdigit() or int(class_id) >= len(class_names):
                        errors.append({"row": str(index), "image_id": image_id, "field": "label_path", "issue": f"class ID {class_id} is outside data.yaml class range 0..{len(class_names) - 1}"})
            try:
                label_is_empty = not label_path.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeError):
                label_is_empty = False
            if label_is_empty and row.get("annotation_status") not in {"empty", "needs_review"}:
                errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "blank label file must be explicitly empty or marked needs_review"})
            if not label_is_empty and row.get("annotation_status") == "empty":
                errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "empty status conflicts with nonempty label file"})
            if row.get("annotation_status") in {"annotated", "adjudicated"} and label_boxes == 0:
                errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "annotated/adjudicated status requires at least one valid box"})
            if row.get("annotation_status") == "unlabeled":
                errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "unlabeled status conflicts with an existing label file"})
            if row.get("annotation_status") == "empty" and not label_is_empty:
                errors.append({"row": str(index), "image_id": image_id, "field": "annotation_status", "issue": "empty status requires an empty label file"})
        try:
            if row.get("recording_date"):
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["recording_date"]):
                    raise ValueError("not canonical YYYY-MM-DD")
                date.fromisoformat(row["recording_date"])
        except ValueError:
            errors.append({"row": str(index), "image_id": image_id, "field": "recording_date", "issue": "expected ISO-8601 date YYYY-MM-DD"})
        try:
            if row.get("captured_at"):
                timestamp = datetime.fromisoformat(row["captured_at"])
                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    raise ValueError("timezone is required")
        except ValueError:
            errors.append({"row": str(index), "image_id": image_id, "field": "captured_at", "issue": "expected ISO-8601 timestamp with timezone"})
        if row.get("source_group_basis") in {"unknown", "date_camera_proxy"} or row.get("annotation_status") in {"needs_review", "unlabeled", "ignore_only"}:
            ambiguous.append({"row": str(index), "image_id": image_id, "source_group_basis": row.get("source_group_basis", ""), "annotation_status": row.get("annotation_status", ""), "issue": "proxy/unknown provenance or annotation requires review"})
        if not row.get("provenance") or "unknown" not in row.get("provenance", "").lower() and row.get("source_group_basis") == "unknown":
            ambiguous.append({"row": str(index), "image_id": image_id, "source_group_basis": row.get("source_group_basis", ""), "annotation_status": row.get("annotation_status", ""), "issue": "source provenance not fully verified"})
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "invalid_records.csv", ["row", "image_id", "field", "issue"], errors)
    write_csv(out_dir / "ambiguous_records.csv", ["row", "image_id", "source_group_basis", "annotation_status", "issue"], ambiguous)
    counts = Counter(row.get("split", "") for row in rows)
    import json
    result = {"valid": not errors, "rows": len(rows), "split_counts": dict(counts), "error_count": len(errors), "ambiguous_count": len(ambiguous), "errors": errors, "ambiguous": ambiguous}
    (out_dir / "manifest_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/derived/v1/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/broiler-chicken-hh3fw"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/derived/v1"))
    args = parser.parse_args()
    result = validate_manifest(args.manifest, args.dataset_root, args.out_dir)
    print(f"Rows: {result['rows']}; errors: {result['error_count']}; ambiguous: {result['ambiguous_count']}")
    print("VALID" if result["valid"] else "INVALID")
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
