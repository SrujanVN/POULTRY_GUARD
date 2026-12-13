"""Shared, read-only dataset scanning and validation helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Iterable

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
REQUIRED_COLUMNS = [
    "image_id", "image_path", "label_path", "image_sha256", "label_sha256",
    "source_group_id", "source_group_basis", "camera_id", "recording_date",
    "captured_at", "split", "provenance", "annotation_status", "annotation_version",
]
EXTRA_COLUMNS = [
    "source_video_id", "farm_id", "house_id", "roboflow_project", "roboflow_version",
    "roboflow_image_id", "parent_image_id", "augmentation_id", "frame_index",
    "frame_timestamp_ms", "width", "height", "sample_method", "sample_seed",
    "duplicate_component_id", "phash64", "exclusion_reason", "source_split",
    "box_count", "class_distribution_json",
]
MANIFEST_COLUMNS = REQUIRED_COLUMNS + EXTRA_COLUMNS
YOLO_ROW_RE = re.compile(r"^\s*(\d+)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(relative_path: str) -> str:
    return "gelv9_" + hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]


def yolo_stats(label_path: Path | None) -> tuple[int, dict[str, int], list[str]]:
    if label_path is None or not label_path.is_file():
        return 0, {}, ["label file missing"]
    rows = 0
    classes: dict[str, int] = {}
    problems: list[str] = []
    try:
        text = label_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return 0, {}, [f"label read error: {exc}"]
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = YOLO_ROW_RE.match(line)
        if not match:
            problems.append(f"line {line_number}: expected class and four numeric values")
            continue
        class_id = int(match.group(1))
        try:
            xc, yc, width, height = (float(match.group(i)) for i in range(2, 6))
        except ValueError:
            problems.append(f"line {line_number}: nonnumeric coordinate")
            continue
        values = (xc, yc, width, height)
        if not all(map(lambda value: value == value and abs(value) != float("inf"), values)):
            problems.append(f"line {line_number}: nonfinite coordinate")
            continue
        if width <= 0 or height <= 0:
            problems.append(f"line {line_number}: nonpositive box size")
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < width <= 1 and 0 < height <= 1):
            problems.append(f"line {line_number}: coordinate/size outside normalized range")
        if xc - width / 2 < -1e-6 or yc - height / 2 < -1e-6 or xc + width / 2 > 1 + 1e-6 or yc + height / 2 > 1 + 1e-6:
            problems.append(f"line {line_number}: box extends beyond image bounds")
        rows += 1
        classes[str(class_id)] = classes.get(str(class_id), 0) + 1
    return rows, classes, problems


def image_size(path: Path) -> tuple[int | None, int | None, str | None]:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None, None, "image decode failed"
    height, width = image.shape[:2]
    return int(width), int(height), None


def scan_images(dataset_root: Path) -> Iterable[tuple[str, Path, Path | None, str]]:
    for split in ("train", "valid", "test"):
        image_dir = dataset_root / split / "images"
        if not image_dir.is_dir():
            continue
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                label_path = dataset_root / split / "labels" / (image_path.stem + ".txt")
                yield split, image_path, label_path if label_path.is_file() else None, image_path.relative_to(dataset_root).as_posix()


def parse_filename_proxy(filename: str) -> tuple[str | None, str | None]:
    """Parse only the dataset's documented date/camera filename patterns."""
    patterns = (
        re.compile(r"rpi_(20\d{6})_\d{4}_cam_(\d+)(?:_|\.)", re.IGNORECASE),
        re.compile(r"rpicam_(\d+)_(\d{6})\d{6}(?:_|\.)", re.IGNORECASE),
    )
    match = patterns[0].search(filename)
    if match:
        date_text, camera = match.groups()
        try:
            parsed = date(int(date_text[:4]), int(date_text[4:6]), int(date_text[6:8]))
        except ValueError:
            return None, None
        return parsed.isoformat(), camera
    match = patterns[1].search(filename)
    if match:
        camera, short_date = match.groups()
        try:
            parsed = date(2000 + int(short_date[:2]), int(short_date[2:4]), int(short_date[4:6]))
        except ValueError:
            return None, None
        return parsed.isoformat(), camera
    return None, None


def load_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_yolo_class_names(dataset_root: Path) -> list[str]:
    yaml_path = dataset_root / "data.yaml"
    try:
        text = yaml_path.read_text(encoding="utf-8")
    except OSError:
        return []
    match = re.search(r"(?m)^names:\s*\[(.*?)\]\s*$", text)
    if not match:
        return []
    return [part.strip().strip("'\"") for part in match.group(1).split(",") if part.strip()]


def json_compact(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
