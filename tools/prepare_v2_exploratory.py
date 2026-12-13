"""Build a frozen, non-destructive exploratory YOLO dataset from derived/v1.

Run from the repository root with Python 3.12. This script copies source files;
it never edits source images, labels, v1 artifacts, or model/application files.
It refuses to overwrite an existing v2 release.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "broiler-chicken-hh3fw"
V1 = ROOT / "datasets" / "derived" / "v1"
DEST = ROOT / "datasets" / "derived" / "v2_exploratory"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def valid_label(path: Path) -> tuple[bool, int, Counter, str]:
    try:
        content = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        return False, 0, Counter(), f"label_read_error:{type(exc).__name__}"
    if not content:
        return False, 0, Counter(), "empty_label"
    counts: Counter = Counter()
    for line_no, line in enumerate(content.splitlines(), 1):
        values = line.split()
        if len(values) != 5:
            return False, 0, counts, f"label_columns_line_{line_no}"
        try:
            cls = int(values[0])
            x, y, w, h = map(float, values[1:])
        except ValueError:
            return False, 0, counts, f"label_numeric_line_{line_no}"
        if cls != 0 or not all(map(lambda x: x == x and abs(x) != float("inf"), (x, y, w, h))):
            return False, 0, counts, f"label_class_or_nonfinite_line_{line_no}"
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                and x - w / 2 >= -1e-6 and y - h / 2 >= -1e-6
                and x + w / 2 <= 1 + 1e-6 and y + h / 2 <= 1 + 1e-6):
            return False, 0, counts, f"label_box_bounds_line_{line_no}"
        counts[str(cls)] += 1
    return True, sum(counts.values()), counts, ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DEST)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        raise SystemExit(f"Refusing to overwrite existing frozen release: {dest}")
    if not SOURCE.is_dir() or not V1.is_dir():
        raise SystemExit("Expected original dataset and derived/v1 were not found")

    manifest = read_csv(V1 / "manifest.csv")
    split_rows = read_csv(V1 / "group_split_manifest.csv")
    phash_rows = read_csv(V1 / "phash_candidates.csv")
    if len(manifest) != 2598 or len(split_rows) != len(manifest):
        raise SystemExit("v1 manifest reconciliation failed")
    split_by_id = {r["image_id"]: r for r in split_rows}
    if len(split_by_id) != len(split_rows):
        raise SystemExit("Duplicate image_id in split manifest")
    joined = []
    for row in manifest:
        split = split_by_id.get(row["image_id"])
        if split is None:
            raise SystemExit(f"Split row missing: {row['image_id']}")
        item = {**row, "proposed_split": split["split"],
                "split_group_id": split.get("split_group_id", ""),
                "near_duplicate_review_status": split.get("near_duplicate_review_status", "")}
        joined.append(item)
    by_id = {r["image_id"]: r for r in joined}

    # Unresolved candidate edges must not cross the retained development splits.
    crossing = []
    for pair in phash_rows:
        a, b = by_id[pair["image_id_a"]], by_id[pair["image_id_b"]]
        decision = (pair.get("review_decision") or "").strip()
        if decision not in {"confirmed_related", "reviewed_distinct", "quarantine"}:
            if {a["proposed_split"], b["proposed_split"]} == {"train", "validation"}:
                crossing.append((pair["image_id_a"], pair["image_id_b"]))
    if crossing:
        raise SystemExit(f"Unresolved pHash train/validation crossing remains: {crossing[:3]}")

    include, excluded = [], []
    label_counts, group_sets = Counter(), defaultdict(set)
    total_boxes = 0
    for row in joined:
        reason = ""
        split = row["proposed_split"]
        if split not in {"train", "validation"}:
            reason = f"not_development_split:{split}"
        elif row.get("source_split") == "test":
            reason = "source_test_never_used"
        else:
            image = SOURCE / row["image_path"]
            label = SOURCE / row["label_path"]
            if not image.is_file() or not label.is_file():
                reason = "missing_image_or_label"
            elif sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
                reason = "source_hash_mismatch"
            else:
                try:
                    with Image.open(image) as im:
                        im.verify()
                    with Image.open(image) as im:
                        width, height = im.size
                except Exception:
                    reason = "unreadable_image"
                    width = height = 0
                if not reason and (int(row["width"]) != width or int(row["height"]) != height):
                    reason = "image_dimension_mismatch"
                if not reason:
                    ok, boxes, classes, label_error = valid_label(label)
                    if not ok:
                        reason = label_error
                    else:
                        row["validated_box_count"] = boxes
                        row["class_counts"] = dict(classes)
                        row["width_verified"] = width
                        row["height_verified"] = height
        if reason:
            excluded.append({**row, "exclusion_reason_v2": reason})
        else:
            include.append(row)
            label_counts[split] += 1
            total_boxes += row["validated_box_count"]
            group_sets[split].add(row["split_group_id"] or row["source_group_id"])
    if {r["source_split"] for r in include} & {"test"}:
        raise SystemExit("Source-test rows entered v2")
    if group_sets["train"] & group_sets["validation"]:
        raise SystemExit("Source/split group crosses retained splits")
    if Counter(r["proposed_split"] for r in include) != Counter({"train": 1623, "validation": 351}):
        raise SystemExit(f"Unexpected include counts: {Counter(r['proposed_split'] for r in include)}")

    for part in ("train", "validation"):
        (dest / "images" / part).mkdir(parents=True)
        (dest / "labels" / part).mkdir(parents=True)
    release_rows, split_manifest = [], []
    copied_hashes = []
    for row in include:
        split = row["proposed_split"]
        ext = Path(row["image_path"]).suffix.lower()
        out_img = dest / "images" / split / f"{row['image_id']}{ext}"
        out_lbl = dest / "labels" / split / f"{row['image_id']}.txt"
        shutil.copy2(SOURCE / row["image_path"], out_img)
        shutil.copy2(SOURCE / row["label_path"], out_lbl)
        ih, lh = sha256(out_img), sha256(out_lbl)
        if (ih, lh) != (row["image_sha256"], row["label_sha256"]):
            raise SystemExit(f"Copied artifact hash mismatch: {row['image_id']}")
        copied_hashes.extend([(out_img.relative_to(dest).as_posix(), ih),
                              (out_lbl.relative_to(dest).as_posix(), lh)])
        release_rows.append({
            "image_id": row["image_id"], "image_path": out_img.relative_to(dest).as_posix(),
            "label_path": out_lbl.relative_to(dest).as_posix(), "source_image_path": row["image_path"],
            "source_label_path": row["label_path"], "image_sha256": ih, "label_sha256": lh,
            "source_group_id": row["source_group_id"], "source_group_basis": row["source_group_basis"],
            "split_group_id": row["split_group_id"], "source_split": row["source_split"],
            "split": split, "annotation_status": row["annotation_status"],
            "width": row["width_verified"], "height": row["height_verified"],
            "box_count": row["validated_box_count"], "provenance": row["provenance"],
        })
        split_manifest.append({"image_id": row["image_id"], "split": split,
                               "split_group_id": row["split_group_id"],
                               "source_group_id": row["source_group_id"],
                               "source_group_basis": row["source_group_basis"]})
    fields = list(release_rows[0])
    write_csv(dest / "manifest.csv", release_rows, fields)
    write_csv(dest / "split_manifest.csv", split_manifest, list(split_manifest[0]))
    write_csv(dest / "exclusion_report.csv", excluded, list(excluded[0]))

    (dest / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/validation\nnc: 1\nnames:\n  0: chicken\n",
        encoding="utf-8")
    stats = {
        "release": "v2_exploratory", "source_manifest_rows": len(manifest),
        "included_images": dict(Counter(r["split"] for r in release_rows)),
        "included_total": len(release_rows), "excluded_total": len(excluded),
        "excluded_by_reason": dict(Counter(r["exclusion_reason_v2"] for r in excluded)),
        "box_count_total": total_boxes, "class_box_counts": {"chicken": total_boxes},
        "box_counts_by_split": {split: sum(int(r["box_count"]) for r in release_rows if r["split"] == split)
                                for split in ("train", "validation")},
        "annotation_status_counts": dict(Counter(r["annotation_status"] for r in release_rows)),
        "image_dimensions_counts": dict(Counter(f"{r['width']}x{r['height']}" for r in release_rows)),
        "aspect_orientation_counts": dict(Counter(
            "square" if int(r["width"]) == int(r["height"]) else
            "landscape" if int(r["width"]) > int(r["height"]) else "portrait"
            for r in release_rows)),
        "missing_image_or_label_count": sum(1 for r in excluded if r["exclusion_reason_v2"] == "missing_image_or_label"),
        "invalid_nonempty_annotation_count": sum(1 for r in excluded if r["exclusion_reason_v2"].startswith("label_")),
        "groups_by_split": {k: len(v) for k, v in group_sets.items()},
        "group_basis": "date_camera_proxy only; not verified source independence",
        "unresolved_phash_candidates": len(phash_rows),
        "unresolved_phash_cross_split_edges_included": 0,
        "phash_candidates_unreviewed_are_not_confirmed_duplicates": True,
        "source_test_included": 0, "seed_for_v1_split": 42,
        "integrity": "copied image/label hashes equal the original manifest hashes",
    }
    (dest / "dataset_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    report = f"""# v2 Exploratory Training Readiness

This frozen release copies data from the original GEL export according to the v1 proposed split. It excludes all quarantine rows and every row that fails strict image/label checks. No image or annotation has been edited or synthesized.

## Release counts

- Train: **{stats['included_images'].get('train', 0)}** images / **{len(group_sets['train'])}** date-camera proxy groups.
- Validation: **{stats['included_images'].get('validation', 0)}** images / **{len(group_sets['validation'])}** date-camera proxy groups.
- Excluded from this release: **{len(excluded)}** of **{len(manifest)}** source images.
- Valid chicken boxes: **{total_boxes}**.
- Original source-test images included: **0**.

## Integrity and limitations

Every copied image and label SHA-256 matches its source manifest hash. Labels are non-empty, contain class 0 only, and have normalized in-bounds boxes. Train/validation group IDs are disjoint. Unreviewed pHash candidates were not declared duplicates; unresolved edges crossing the selected splits are forbidden and none remain.

Grouping uses filename-derived date-camera proxies. This does not establish source-video, farm, session, or camera independence. The source test partition is excluded because of known contamination/exposure. This release supports exploratory training only; validation results are not a formal E0-versus-E1 comparison. A newly collected independent external test set is required for formal evaluation.

The existing E0 weights and their historic training setup are not modified. See repository `E1_TRAINING_CONFIG.yaml` and `E1_TRAINING_READINESS.md` before starting a Kaggle run.
"""
    (dest / "TRAINING_READINESS.md").write_text(report, encoding="utf-8")
    # Hash the frozen CSV/YAML/JSON/report as well as every copied source artifact.
    for path in sorted(p for p in dest.rglob("*") if p.is_file()):
        if path.name == "checksums.sha256":
            continue
        copied_hashes.append((path.relative_to(dest).as_posix(), sha256(path)))
    (dest / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(set(copied_hashes))), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
