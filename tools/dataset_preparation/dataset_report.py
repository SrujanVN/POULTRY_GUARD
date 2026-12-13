"""Summarize manifest, labels, duplicate review, and proposed group split."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .common import load_manifest
except ImportError:  # direct script execution
    from common import load_manifest


def make_report(manifest_path: Path, duplicate_dir: Path, split_manifest: Path, validation_json: Path | None = None, group_split_report: Path | None = None) -> tuple[dict[str, object], str]:
    _, rows = load_manifest(split_manifest if split_manifest.exists() else manifest_path)
    source_rows = rows
    splits = Counter(row.get("split", "") for row in source_rows)
    source_splits = Counter(row.get("source_split", "") for row in source_rows)
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    groups_by_basis: Counter[str] = Counter()
    group_basis_by_id: dict[str, str] = {}
    for row in rows:
        basis = row.get("source_group_basis", "unknown") or "unknown"
        groups_by_basis[basis] += 1
        group_basis_by_id[row.get("source_group_id", "")] = basis
        group_id = row.get("split_group_id") or row.get("source_group_id")
        if group_id:
            groups_by_split[row.get("split", "")].add(group_id)
    class_distribution: Counter[str] = Counter()
    boxes_by_split: Counter[str] = Counter()
    empty_by_split: Counter[str] = Counter()
    split_group_members: dict[str, set[str]] = defaultdict(set)
    duplicate_split_members: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split = row.get("split", "")
        boxes_by_split[split] += int(row.get("box_count", "0") or 0)
        if int(row.get("box_count", "0") or 0) == 0 and row.get("label_path"):
            empty_by_split[split] += 1
        if row.get("split_group_id") and row.get("split") in {"train", "validation"}:
            split_group_members[row["split_group_id"]].add(split)
        if row.get("duplicate_component_id") and row.get("split") in {"train", "validation"}:
            duplicate_split_members[row["duplicate_component_id"]].add(split)
        try:
            distribution = json.loads(row.get("class_distribution_json", "{}") or "{}")
        except json.JSONDecodeError:
            distribution = {}
        for name, count in distribution.items():
            class_distribution[name] += int(count)
    empty = sum(int(row.get("box_count", "0") or 0) == 0 and bool(row.get("label_path")) for row in rows)
    needs_review = sum(row.get("annotation_status") == "needs_review" for row in rows)
    unlabeled = sum(row.get("annotation_status") == "unlabeled" for row in rows)
    exact_path = duplicate_dir / "exact_duplicates.csv"
    near_path = duplicate_dir / "phash_candidates.csv"
    def csv_data_rows(path: Path) -> int:
        if not path.exists():
            return 0
        with path.open(encoding="utf-8") as stream:
            return max(0, sum(1 for _ in stream) - 1)

    exact_pairs = csv_data_rows(exact_path)
    near_pairs = csv_data_rows(near_path)
    row_by_id = {row.get("image_id", ""): row for row in rows}
    exact_annotation_disagreements = 0
    if exact_path.exists():
        import csv
        with exact_path.open(encoding="utf-8", newline="") as stream:
            for pair in csv.DictReader(stream):
                left = row_by_id.get(pair.get("image_id_a", ""), {})
                right = row_by_id.get(pair.get("image_id_b", ""), {})
                if left.get("label_sha256") != right.get("label_sha256"):
                    exact_annotation_disagreements += 1
    cross_near = 0
    cross_near_by_pair: Counter[str] = Counter()
    if near_path.exists():
        import csv
        with near_path.open(encoding="utf-8", newline="") as stream:
            for pair in csv.DictReader(stream):
                if pair.get("split_a") != pair.get("split_b"):
                    cross_near += 1
                    key = "-".join(sorted((pair.get("split_a", ""), pair.get("split_b", ""))))
                    cross_near_by_pair[key] += 1
    validation: dict[str, object] = {}
    if validation_json and validation_json.exists():
        validation = json.loads(validation_json.read_text(encoding="utf-8"))
    split_report: dict[str, object] = {}
    if group_split_report and group_split_report.exists():
        split_report = json.loads(group_split_report.read_text(encoding="utf-8"))
    invalid_ids = {item.get("image_id", "") for item in validation.get("errors", []) if item.get("image_id")}
    checked = bool(validation)
    valid_train_images = sum(row.get("split") == "train" and row.get("image_id") not in invalid_ids for row in rows) if checked else None
    valid_validation_images = sum(row.get("split") == "validation" and row.get("image_id") not in invalid_ids for row in rows) if checked else None
    group_stats = {split: len(ids) for split, ids in groups_by_split.items()}
    split_stats = {
        split: {"images": splits[split], "boxes": boxes_by_split[split], "empty_labels": empty_by_split[split], "groups": group_stats.get(split, 0)}
        for split in sorted(splits)
    }
    group_overlap = any(len(split_set) > 1 for split_set in split_group_members.values())
    duplicate_overlap = any(len(split_set) > 1 for split_set in duplicate_split_members.values())
    summary: dict[str, object] = {
        "rows": len(rows), "source_partition_image_counts": dict(source_splits), "proposed_split_image_counts": dict(splits),
        "valid_train_images": valid_train_images, "valid_validation_images": valid_validation_images,
        "quarantined_images": splits.get("quarantine", 0),
        "proposed_split_statistics": split_stats, "group_split_overlap": group_overlap, "duplicate_component_overlap": duplicate_overlap,
        "class_box_distribution": dict(class_distribution), "empty_label_files": empty,
        "empty_label_files_needing_review": needs_review, "missing_label_files": unlabeled,
        "source_group_basis_row_counts": dict(groups_by_basis), "source_groups_unique": len(group_basis_by_id),
        "verified_source_groups": sum(basis not in {"unknown", "date_camera_proxy"} for basis in group_basis_by_id.values()),
        "proxy_source_groups": sum(basis == "date_camera_proxy" for basis in group_basis_by_id.values()),
        "unknown_source_groups": sum(basis == "unknown" for basis in group_basis_by_id.values()),
        "unknown_lineage_images": sum(row.get("source_group_basis") == "unknown" for row in rows),
        "group_counts_by_proposed_split": group_stats,
        "confirmed_exact_duplicate_pairs": exact_pairs, "unreviewed_phash_candidates": near_pairs,
        "exact_duplicate_pairs_with_different_label_bytes": exact_annotation_disagreements,
        "manually_confirmed_near_duplicate_pairs": split_report.get("manually_confirmed_related_candidate_pairs", 0),
        "manually_reviewed_distinct_candidate_pairs": split_report.get("manually_reviewed_distinct_candidate_pairs", 0),
        "manually_quarantined_near_duplicate_pairs": split_report.get("manually_quarantined_candidate_pairs", 0),
        "unreviewed_cross_split_candidate_pairs_quarantined": split_report.get("unreviewed_cross_split_candidate_pairs_quarantined", 0),
        "cross_source_partition_phash_candidates": cross_near, "cross_partition_candidates_by_pair": dict(cross_near_by_pair),
        "phash_method": "grayscale 32x32 OpenCV INTER_AREA resize; 8x8 DCT; median of 63 non-DC coefficients; strict greater-than bits; Hamming distance <=4; exact-byte pairs excluded from near-candidate CSV",
        "manifest_validation_errors": validation.get("error_count", "not-run"),
        "ambiguous_records": validation.get("ambiguous_count", "not-run"),
        "provenance_note": "No verified Roboflow source/parent IDs are present in this export. date_camera_proxy is filename-derived grouping, not verified lineage; unknown stays unknown.",
        "existing_test_policy": "All rows from source_split=test are quarantined and excluded from the proposed development split.",
    }
    lines = [
        "# Dataset Preparation Report", "", "Generated from the derived manifest and audit artifacts. Original dataset files were read only.", "",
        "## Inventory", "", f"- Manifest rows: **{len(rows)}**", f"- Original partition counts: `{json.dumps(dict(source_splits), sort_keys=True)}`", f"- Proposed counts: `{json.dumps(dict(splits), sort_keys=True)}`", f"- Structurally valid development images: **{valid_train_images if checked else 'not validated'} train / {valid_validation_images if checked else 'not validated'} validation**; quarantined: **{splits.get('quarantine', 0)}**.", f"- Proposed image/box/empty/group statistics: `{json.dumps(split_stats, sort_keys=True)}`", f"- Class box distribution: `{json.dumps(dict(class_distribution), sort_keys=True)}`", f"- Empty label files: **{empty}**, all blank files remain marked for review: **{needs_review}**", f"- Missing labels: **{unlabeled}**", "",
        "## Provenance and groups", "", "Verified source/augmentation lineage is absent from the inspected export. Filename-derived date-camera values are proxies; unparseable provenance remains unknown. Unknown-lineage images are excluded from development by default.", "", f"- Rows by source-group basis: `{json.dumps(dict(groups_by_basis), sort_keys=True)}`", f"- Unique source groups across manifest: **{len(group_basis_by_id)}** (verified {sum(basis not in {'unknown', 'date_camera_proxy'} for basis in group_basis_by_id.values())}; date-camera proxy {sum(basis == 'date_camera_proxy' for basis in group_basis_by_id.values())}; unknown {sum(basis == 'unknown' for basis in group_basis_by_id.values())}).", f"- Unknown-lineage images: **{summary['unknown_lineage_images']}**.", f"- Unique groups by proposed split: `{json.dumps(group_stats, sort_keys=True)}`", f"- Group overlap across proposed splits: **{group_overlap}**; confirmed duplicate-component overlap: **{duplicate_overlap}**.", "- The current `test` partition is quarantined and was not used to form train/validation.", "",
        "## Duplicate review", "", f"- Confirmed exact duplicate pairs by byte SHA-256: **{exact_pairs}**", f"- Exact-duplicate pairs whose label bytes differ: **{exact_annotation_disagreements}**", f"- Unreviewed pHash candidate pairs: **{near_pairs}** (cross-source-partition candidates: **{cross_near}**)", f"- Manually confirmed related-source candidates: **{summary['manually_confirmed_near_duplicate_pairs']}**; manually reviewed distinct: **{summary['manually_reviewed_distinct_candidate_pairs']}**; manually quarantined: **{summary['manually_quarantined_near_duplicate_pairs']}**.", f"- Unreviewed candidate edges crossing the proposed train/validation split caused **{summary['unreviewed_cross_split_candidate_pairs_quarantined']}** candidate pairs' endpoint groups to be quarantined.", f"- Cross-partition candidates by original split: `{json.dumps(dict(cross_near_by_pair), sort_keys=True)}`.", f"- pHash settings: {summary['phash_method']}.", "- pHash candidates are review leads only; none is automatically called a confirmed duplicate. Fill the generated `review_decision` column with `confirmed_related`, `reviewed_distinct`, or `quarantine` and regenerate the split manifest. The list uses explicitly pinned settings; compare with prior audit totals only after normalizing those settings.", "",
        "## Validation", "", f"- Manifest errors: **{validation.get('error_count', 'not run')}**", f"- Ambiguous/proxy or needs-review records: **{validation.get('ambiguous_count', 'not run')}**", "- Consult `invalid_records.csv`, `ambiguous_records.csv`, and `manifest_validation.json` for record-level details.", "",
        "## Limitations", "", "The group-disjoint assignment is conservative only to the extent that date-camera filename parsing identifies shared sources. It cannot establish parent/augmentation identity or substitute for the independent external test requirements. No training or source-data edits were performed.", "",
    ]
    return summary, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/derived/v1/manifest.csv"))
    parser.add_argument("--split-manifest", type=Path, default=Path("datasets/derived/v1/group_split_manifest.csv"))
    parser.add_argument("--duplicate-dir", type=Path, default=Path("datasets/derived/v1"))
    parser.add_argument("--validation-json", type=Path, default=Path("datasets/derived/v1/manifest_validation.json"))
    parser.add_argument("--group-split-report", type=Path, default=Path("datasets/derived/v1/group_split_report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/derived/v1"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary, markdown = make_report(args.manifest, args.duplicate_dir, args.split_manifest, args.validation_json, args.group_split_report)
    (args.out_dir / "dataset_preparation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "dataset_preparation_report.md").write_text(markdown, encoding="utf-8")
    print(f"Wrote report to {args.out_dir}")


if __name__ == "__main__":
    main()
