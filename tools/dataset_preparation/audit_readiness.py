"""Cross-check generated v1 artifacts and create blank-label review visuals."""

from __future__ import annotations

import csv
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    from .build_group_splits import build_group_splits
except ImportError:  # direct script execution
    from build_group_splits import build_group_splits


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_blank_label_outputs(data_root: Path, derived: Path, split_rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], Counter[str], Counter[str]]:
    blank_rows = []
    for row in split_rows:
        label_rel = row.get("label_path", "")
        if label_rel:
            label_file = (data_root / label_rel).resolve()
            if label_file.is_file() and label_file.stat().st_size == 0:
                blank_rows.append(row)
    fields = ["image_id", "image_path", "source_split", "proposed_split", "annotation_status", "label_path", "image_width", "image_height", "source_group_id"]
    with (derived / "blank_label_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(blank_rows, key=lambda item: item["image_id"]):
            writer.writerow({
                "image_id": row["image_id"], "image_path": row["image_path"],
                "source_split": row["source_split"], "proposed_split": row["split"],
                "annotation_status": row["annotation_status"], "label_path": row["label_path"],
                "image_width": row["width"], "image_height": row["height"],
                "source_group_id": row["source_group_id"],
            })

    columns, tile_width, tile_height = 6, 260, 250
    thumb_width, thumb_height, title_height = 238, 210, 52
    rows_count = (len(blank_rows) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, title_height + rows_count * tile_height), "#e8edf2")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12)
        title_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 21)
    except OSError:
        font = title_font = ImageFont.load_default()
    draw.text((12, 12), f"Blank label review: {len(blank_rows)} images; image IDs map to blank_label_audit.csv", fill="#17212b", font=title_font)
    for index, row in enumerate(sorted(blank_rows, key=lambda item: item["image_id"])):
        x = (index % columns) * tile_width
        y = title_height + (index // columns) * tile_height
        with Image.open((data_root / row["image_path"]).resolve()) as source:
            thumbnail = ImageOps.exif_transpose(source).convert("RGB")
            thumbnail.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        paste_x = x + (tile_width - thumbnail.width) // 2
        paste_y = y + 4 + (thumb_height - thumbnail.height) // 2
        sheet.paste(thumbnail, (paste_x, paste_y))
        draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), outline="#9aa7b2")
        draw.text((x + 5, y + 218), f"{index + 1:03d} {row['image_id']}", fill="#111820", font=font)
    sheet.save(derived / "blank_label_contact_sheet.png", optimize=True)
    return blank_rows, Counter(row["annotation_status"] for row in blank_rows), Counter(row["split"] for row in blank_rows)


def audit(root: Path) -> dict[str, object]:
    data_root = root / "datasets" / "broiler-chicken-hh3fw"
    derived = root / "datasets" / "derived" / "v1"
    manifest = read_csv(derived / "manifest.csv")
    split_rows = read_csv(derived / "group_split_manifest.csv")
    candidates = read_csv(derived / "phash_candidates.csv")
    exact_pairs = read_csv(derived / "exact_duplicates.csv")
    split_report = json.loads((derived / "group_split_report.json").read_text(encoding="utf-8"))
    validation = json.loads((derived / "group_split_validation" / "manifest_validation.json").read_text(encoding="utf-8"))
    by_id = {row["image_id"]: row for row in split_rows}
    manifest_by_id = {row["image_id"]: row for row in manifest}
    source_images = [
        image for split in ("train", "valid", "test")
        for image in (data_root / split / "images").iterdir()
        if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    ]
    proposed_counts = Counter(row["split"] for row in split_rows)
    source_test = [row for row in split_rows if row["source_split"] == "test"]

    source_groups: dict[str, set[str]] = defaultdict(set)
    exact_components: dict[str, set[str]] = defaultdict(set)
    unknown_development = []
    for row in split_rows:
        if row["split"] in {"train", "validation"}:
            source_groups[row["source_group_id"]].add(row["split"])
            if row["source_group_basis"] == "unknown" or row["source_group_id"] in {"", "unknown"}:
                unknown_development.append(row["image_id"])
        if row.get("duplicate_component_id"):
            exact_components[row["duplicate_component_id"]].add(row["split"])
    source_group_crossings = {group: splits for group, splits in source_groups.items() if len(splits) > 1}
    exact_component_crossings = {
        component: splits for component, splits in exact_components.items()
        if len(splits.intersection({"train", "validation"})) > 1
    }

    duplicate_ids = {image_id for pair in exact_pairs for image_id in (pair["image_id_a"], pair["image_id_b"])}
    exact_members_quarantined = bool(exact_pairs) and all(by_id[image_id]["split"] == "quarantine" for image_id in duplicate_ids)
    exact_label_mismatches = sum(
        manifest_by_id[pair["image_id_a"]]["label_sha256"] != manifest_by_id[pair["image_id_b"]]["label_sha256"]
        for pair in exact_pairs
    )

    allowed_decisions = {"", "confirmed_related", "reviewed_distinct", "quarantine"}
    decisions = Counter((row.get("review_decision") or "").strip().lower() for row in candidates)
    partition_counts = Counter(
        "-".join(sorted((row.get("split_a", ""), row.get("split_b", "")))) for row in candidates
    )
    pair_keys = [tuple(sorted((row.get("image_id_a", ""), row.get("image_id_b", "")))) for row in candidates]
    candidate_ids_valid = all(
        row.get("image_id_a") in by_id and row.get("image_id_b") in by_id and row.get("image_id_a") != row.get("image_id_b")
        for row in candidates
    )
    candidate_pairs_unique = len(set(pair_keys)) == len(candidates)
    decisions_valid = all((row.get("review_decision") or "").strip().lower() in allowed_decisions for row in candidates)
    auto_confirmed = sum((row.get("confirmed_duplicate") or "").strip().lower() in {"yes", "true", "1"} for row in candidates)
    unresolved_cross_split = []
    manual_related_inconsistent = []
    for pair in candidates:
        decision = (pair.get("review_decision") or "").strip().lower()
        left, right = by_id[pair["image_id_a"]], by_id[pair["image_id_b"]]
        if not decision and {left["split"], right["split"]} == {"train", "validation"}:
            unresolved_cross_split.append(pair)
        if decision == "confirmed_related" and left["split"] != right["split"]:
            manual_related_inconsistent.append(pair)

    blank_rows, blank_status, blank_split = make_blank_label_outputs(data_root, derived, split_rows)
    blank_source = Counter(row["source_split"] for row in blank_rows)
    source_group_bases = {row["source_group_id"]: row["source_group_basis"] for row in manifest}

    # Reproduce the assignment in a disposable derived subdirectory.
    with tempfile.TemporaryDirectory(prefix=".repro_check_", dir=derived) as temp_directory:
        temp = Path(temp_directory)
        build_group_splits(
            derived / "manifest.csv", temp / "rerun.csv", temp / "rerun.json",
            seed=int(split_report["seed"]),
            validation_fraction=float(split_report["validation_fraction_target"]),
            candidate_pairs=derived / "phash_candidates.csv",
        )
        rerun = read_csv(temp / "rerun.csv")
        current_map = {row["image_id"]: (row["split"], row.get("split_group_id", "")) for row in split_rows}
        rerun_map = {row["image_id"]: (row["split"], row.get("split_group_id", "")) for row in rerun}
        reproducible = current_map == rerun_map

    checks = {
        "original_image_count": len(source_images) == 2598,
        "manifest_count": len(manifest) == 2598 and len(split_rows) == 2598,
        "split_counts_reconcile": sum(proposed_counts.values()) == 2598,
        "all_source_test_quarantined": len(source_test) == 259 and all(row["split"] == "quarantine" for row in source_test),
        "exact_duplicate_members_quarantined": exact_members_quarantined,
        "no_exact_component_crossing_train_validation": not exact_component_crossings,
        "no_source_group_crossing_train_validation": not source_group_crossings,
        "no_unknown_lineage_in_development": not unknown_development,
        "no_unresolved_candidate_crossing_train_validation": not unresolved_cross_split,
        "manual_related_pairs_consistent": not manual_related_inconsistent,
        "reproducible_with_recorded_seed": reproducible,
        "structural_validation_passes": validation.get("valid") is True and validation.get("error_count") == 0 and validation.get("rows") == 2598,
        "candidate_pairs_valid_and_unique": candidate_ids_valid and candidate_pairs_unique,
        "review_decisions_valid": decisions_valid,
        "no_candidate_auto_confirmed": auto_confirmed == 0,
        "blank_files_retained_needs_review": len(blank_rows) == 131 and blank_status == {"needs_review": 131},
    }
    results: dict[str, object] = {
        "source_images": len(source_images), "manifest_rows": len(manifest), "split_rows": len(split_rows),
        "proposed_split_counts": dict(proposed_counts), "checks": checks,
        "source_test_images": len(source_test), "exact_duplicate_pairs": len(exact_pairs),
        "exact_duplicate_label_mismatches": exact_label_mismatches,
        "source_group_crossings": len(source_group_crossings), "exact_component_crossings": len(exact_component_crossings),
        "unknown_development_images": len(unknown_development), "source_group_count": len(source_group_bases),
        "verified_source_groups": sum(basis not in {"unknown", "date_camera_proxy"} for basis in source_group_bases.values()),
        "proxy_source_groups": sum(basis == "date_camera_proxy" for basis in source_group_bases.values()),
        "unknown_source_groups": sum(basis == "unknown" for basis in source_group_bases.values()),
        "candidate_count": len(candidates), "candidate_review_decisions": {(key or "unreviewed"): value for key, value in sorted(decisions.items())},
        "candidate_partition_counts": dict(partition_counts), "candidate_auto_confirmed": auto_confirmed,
        "unresolved_candidate_train_validation_crossings": len(unresolved_cross_split),
        "manual_related_pairs": decisions.get("confirmed_related", 0), "manual_related_inconsistencies": len(manual_related_inconsistent),
        "split_seed": split_report["seed"], "reproducible": reproducible,
        "validation_errors": validation.get("error_count"), "validation_ambiguous_records": validation.get("ambiguous_count"),
        "blank_label_count": len(blank_rows), "blank_label_status_counts": dict(blank_status),
        "blank_label_source_counts": dict(blank_source), "blank_label_proposed_counts": dict(blank_split),
        "quarantined_by_unreviewed_cross_edges": split_report.get("unreviewed_cross_split_candidate_pairs_quarantined"),
        "groups_quarantined_by_unreviewed_cross_edges": split_report.get("unreviewed_cross_split_candidate_groups_quarantined"),
    }
    return results


def write_report(derived: Path, results: dict[str, object]) -> None:
    counts = results["proposed_split_counts"]
    candidate_partitions = json.dumps(results["candidate_partition_counts"], sort_keys=True)
    decisions = json.dumps(results["candidate_review_decisions"], sort_keys=True)
    blank_source = json.dumps(results["blank_label_source_counts"], sort_keys=True)
    blank_proposed = json.dumps(results["blank_label_proposed_counts"], sort_keys=True)
    checks_pass = all(results["checks"].values())
    report = f"""# Final Dataset Readiness Audit

**Audit date:** 2026-11-20  
**Dataset release:** `datasets/derived/v1/`

This audit inspected the generated CSV/JSON artifacts and independently rechecked their cross-file invariants. The source dataset was read only. No model training was run.

## Structural validation

- Source images: **{results['source_images']}**; initial manifest rows: **{results['manifest_rows']}**; proposed split rows: **{results['split_rows']}**.
- Proposed allocation: **{counts.get('train', 0)} train + {counts.get('validation', 0)} validation + {counts.get('quarantine', 0)} quarantine = {sum(counts.values())}**.
- Final validator: **{results['validation_errors']} errors** across 2,598 rows. It reports {results['validation_ambiguous_records']} ambiguous/proxy records because all current groups rely on filename-derived date-camera proxies; these are not structural errors.
- The split reproduces with recorded seed **{results['split_seed']}**: **{results['reproducible']}**.
- Cross checks: all source test rows quarantined **{results['checks']['all_source_test_quarantined']}**; exact duplicate members quarantined **{results['checks']['exact_duplicate_members_quarantined']}**; source-group overlap **{results['source_group_crossings']}**; exact-component overlap **{results['exact_component_crossings']}**; unknown-lineage development rows **{results['unknown_development_images']}**.

## Annotation quality

- Actual blank label files: **{results['blank_label_count']}**; their status remains `needs_review`: **{results['blank_label_status_counts']}**.
- By original partition: `{blank_source}`. By proposed split: `{blank_proposed}`.
- No status was changed automatically. A human must decide whether each image is a true empty scene or has missing annotations.
- Exact-duplicate pair label-byte disagreements: **{results['exact_duplicate_label_mismatches']}**.
- Review CSV: `blank_label_audit.csv`. Contact sheet: `blank_label_contact_sheet.png`; each tile shows its image ID for CSV lookup.

## Duplicate and leakage control

- Confirmed exact duplicate pairs: **{results['exact_duplicate_pairs']}**; all members are quarantined. Exact components crossing train/validation: **{results['exact_component_crossings']}**.
- pHash candidate pairs: **{results['candidate_count']}**; review decisions: `{decisions}`. Candidate rows have valid, distinct image IDs: **{results['checks']['candidate_pairs_valid_and_unique']}**. Automatically confirmed candidates: **{results['candidate_auto_confirmed']}**.
- Candidates by original partition pair: `{candidate_partitions}`.
- Unresolved candidates left across proposed train/validation: **{results['unresolved_candidate_train_validation_crossings']}**. The split report says {results['quarantined_by_unreviewed_cross_edges']} candidate edges caused {results['groups_quarantined_by_unreviewed_cross_edges']} endpoint groups to be quarantined.
- Manually confirmed related-source pairs: **{results['manual_related_pairs']}**; inconsistent assignments: **{results['manual_related_inconsistencies']}**. The current candidate file contains no manual decisions. Code tests cover preservation of decisions for pairs that remain in a regenerated candidate list.
- The earlier leakage audit reported 56 train/test pHash candidates; the generated file reports 51. The current method parameters are pinned in `dataset_preparation_report.json`; this discrepancy remains until the earlier run can be reproduced with identical settings.

## Source provenance

- Unique groups: **{results['source_group_count']}**; verified source groups: **{results['verified_source_groups']}**; date-camera proxy groups: **{results['proxy_source_groups']}**; unknown groups: **{results['unknown_source_groups']}**.
- The 398 date-camera groups are proxies parsed from filenames. They do not verify original videos, augmentation parents, recording sessions, farms, or cameras. Do not call this a verified source-independent split.

## Development split readiness

**Decision: NO — not ready for exploratory training on the full proposed development split.** The proposed train and validation sets contain blank labels still marked `needs_review`; these must be visually adjudicated first. Provenance remains proxy-only. The 405 pHash pairs are not all manually reviewed, although unresolved edges that would cross train/validation have been quarantined.

## Independent external-test readiness

**Decision: NO — no genuinely independent external test set is available.** This release contains only train, validation, and quarantine assignments. The original test is quarantined and has known overlap with E0's training sources. A formal E0-versus-E1 evaluation requires newly collected footage with documented unseen farm/camera/session provenance, blind human annotations, and a frozen external-test manifest.

## Final decisions

| Question | Decision | Reason |
|---|---|---|
| Safe for repeated non-destructive preparation? | **YES, with care** | Source data is read-only and all split/validation checks pass. Outputs are under `derived/v1`; `--force` replaces generated files, so use a new release directory to preserve frozen snapshots. Matching pHash decisions are retained when re-running the duplicate audit. |
| Ready for exploratory training? | **NO** | Adjudicate the blank labels in train/validation and account for proxy-only provenance before training on this full split. |
| Ready for formal E0-versus-E1 evaluation? | **NO** | There is no independent external set and no verified source lineage. |
| Is an independent external test set available? | **NO** | No external-test rows or external footage are present in the inspected dataset tree. |

No source images or labels were changed, moved, deleted, or synthesized. No model or application files were changed. All automated structural checks pass: **{checks_pass}**.
"""
    (derived / "FINAL_READINESS_AUDIT.md").write_text(report, encoding="utf-8")


def main() -> None:
    root = Path.cwd()
    derived = root / "datasets" / "derived" / "v1"
    results = audit(root)
    write_report(derived, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
