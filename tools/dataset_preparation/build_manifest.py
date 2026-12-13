"""Build a traceable CSV manifest without modifying the source dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .common import MANIFEST_COLUMNS, image_size, json_compact, parse_filename_proxy, read_yolo_class_names, scan_images, sha256_file, stable_id, yolo_stats, write_csv
except ImportError:  # direct script execution
    from common import MANIFEST_COLUMNS, image_size, json_compact, parse_filename_proxy, read_yolo_class_names, scan_images, sha256_file, stable_id, yolo_stats, write_csv


def build_manifest(dataset_root: Path, output: Path, force: bool = False) -> list[dict[str, object]]:
    dataset_root = dataset_root.resolve()
    if output.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {output}; pass --force to replace generated output")
    names = read_yolo_class_names(dataset_root)
    rows: list[dict[str, object]] = []
    for source_split, image_path, label_path, rel_image in scan_images(dataset_root):
        image_id = stable_id(rel_image)
        date, camera = parse_filename_proxy(image_path.name)
        if date and camera:
            group_id = f"proxy-date-camera:{date}:cam-{camera}"
            group_basis = "date_camera_proxy"
            camera_id = f"filename-proxy:{camera}"
        else:
            # Unknown lineage is represented explicitly and never treated as
            # an independently verified source group.
            group_id = "unknown"
            group_basis = "unknown"
            camera_id = ""
        width, height, decode_problem = image_size(image_path)
        box_count, class_counts, label_problems = yolo_stats(label_path)
        if label_path is None:
            annotation_status = "unlabeled"
        elif label_path.stat().st_size == 0:
            # Existing empty files have not been visually adjudicated.
            annotation_status = "needs_review"
        else:
            annotation_status = "annotated"
        split = "quarantine" if source_split == "test" or group_basis == "unknown" else ("validation" if source_split == "valid" else "train")
        problems = ([decode_problem] if decode_problem else []) + label_problems
        if group_basis == "unknown":
            problems.append("unknown source lineage; quarantine until defensible grouping is available")
        row: dict[str, object] = {
            "image_id": image_id,
            "image_path": rel_image,
            "label_path": label_path.relative_to(dataset_root).as_posix() if label_path else "",
            "image_sha256": sha256_file(image_path),
            "label_sha256": sha256_file(label_path) if label_path else "",
            "source_group_id": group_id,
            "source_group_basis": group_basis,
            "camera_id": camera_id,
            "recording_date": date or "",
            "captured_at": "",
            "split": split,
            "provenance": "Roboflow gel/broiler-chicken-hh3fw v9 export; original source lineage unknown",
            "annotation_status": annotation_status,
            "annotation_version": "Roboflow-v9-export-labels; visual status not adjudicated",
            "source_video_id": "", "farm_id": "", "house_id": "",
            "roboflow_project": "gel/broiler-chicken-hh3fw", "roboflow_version": "9",
            "roboflow_image_id": "", "parent_image_id": "", "augmentation_id": "",
            "frame_index": "", "frame_timestamp_ms": "", "width": width or "", "height": height or "",
            "sample_method": "", "sample_seed": "", "duplicate_component_id": "",
            "phash64": "", "exclusion_reason": "; ".join(problems),
            "source_split": source_split, "box_count": box_count,
            "class_distribution_json": json_compact({names[int(k)] if int(k) < len(names) else k: v for k, v in class_counts.items()}),
        }
        rows.append(row)
    if not rows:
        raise ValueError(f"No images found under {dataset_root}")
    write_csv(output, MANIFEST_COLUMNS, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/broiler-chicken-hh3fw"))
    parser.add_argument("--output", type=Path, default=Path("datasets/derived/v1/manifest.csv"))
    parser.add_argument("--force", action="store_true", help="Replace this generated manifest (source dataset is never changed)")
    args = parser.parse_args()
    rows = build_manifest(args.dataset_root, args.output, args.force)
    print(f"Wrote {len(rows)} rows to {args.output}")
    print(f"Source test rows quarantined: {sum(row['source_split'] == 'test' for row in rows)}")
    print(f"Proxy-grouped rows: {sum(row['source_group_basis'] == 'date_camera_proxy' for row in rows)}")
    print(f"Unknown-group rows: {sum(row['source_group_basis'] == 'unknown' for row in rows)}")


if __name__ == "__main__":
    main()
