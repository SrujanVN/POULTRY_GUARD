"""Create a deterministic group-disjoint train/validation proposal.

Exact duplicates and manually confirmed related-source pairs are joined before
splitting. Unknown-lineage rows are quarantined. Unreviewed pHash candidates
that would cross train/validation cause both endpoint groups to be quarantined;
the candidate is never promoted to a confirmed duplicate by this process.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

try:
    from .common import load_manifest, write_csv
except ImportError:  # direct script execution
    from common import load_manifest, write_csv

REVIEW_DECISIONS = {"confirmed_related", "reviewed_distinct", "quarantine"}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            low, high = sorted((a, b))
            self.parent[high] = low


def _read_candidates(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"pHash candidate file is required before splitting: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build_group_splits(
    manifest: Path,
    output: Path,
    report_path: Path,
    seed: int = 42,
    validation_fraction: float = 0.2,
    force: bool = False,
    candidate_pairs: Path | None = None,
) -> dict[str, object]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not force and (output.exists() or report_path.exists()):
        raise FileExistsError("Split output exists; pass --force to replace generated files")
    columns, rows = load_manifest(manifest)
    candidate_path = candidate_pairs or manifest.parent / "phash_candidates.csv"
    candidates = _read_candidates(candidate_path)
    by_id = {row.get("image_id", ""): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Manifest contains duplicate image_id values; validate it before splitting")
    for pair in candidates:
        if pair.get("image_id_a") not in by_id or pair.get("image_id_b") not in by_id:
            raise ValueError("pHash candidate references an image_id absent from the manifest")
        decision = (pair.get("review_decision") or "").strip().lower()
        if decision and decision not in REVIEW_DECISIONS:
            raise ValueError(f"Invalid review_decision {decision!r}; expected one of {sorted(REVIEW_DECISIONS)}")

    known_development = [
        row for row in rows
        if row.get("source_split") in {"train", "valid"}
        and row.get("source_group_basis") != "unknown"
        and row.get("source_group_id") not in {"", "unknown"}
    ]
    unknown_rows = [
        row for row in rows
        if row.get("source_split") in {"train", "valid"}
        and (row.get("source_group_basis") == "unknown" or row.get("source_group_id") in {"", "unknown"})
    ]
    if not known_development:
        raise ValueError("No source train/valid rows with defensible grouping are eligible for development")

    uf = UnionFind()
    source_node_by_id: dict[str, str] = {}
    for row in known_development:
        source_node = "source:" + row["source_group_id"]
        source_node_by_id[row["image_id"]] = source_node
        uf.union("image:" + row["image_id"], source_node)
        uf.union("hash:" + row.get("image_sha256", ""), source_node)

    manual_quarantine_nodes: set[str] = set()
    unknown_candidate_quarantine_nodes: set[str] = set()
    manually_related_pairs = 0
    manually_distinct_pairs = 0
    manually_quarantined_pairs = 0
    for pair in candidates:
        decision = (pair.get("review_decision") or "").strip().lower()
        left_id, right_id = pair["image_id_a"], pair["image_id_b"]
        left_node, right_node = source_node_by_id.get(left_id), source_node_by_id.get(right_id)
        left_unknown = by_id[left_id].get("source_group_basis") == "unknown"
        right_unknown = by_id[right_id].get("source_group_basis") == "unknown"
        if decision == "confirmed_related":
            manually_related_pairs += 1
            if left_node and right_node:
                uf.union(left_node, right_node)
            elif left_unknown and right_node:
                unknown_candidate_quarantine_nodes.add(right_node)
            elif right_unknown and left_node:
                unknown_candidate_quarantine_nodes.add(left_node)
        elif decision == "reviewed_distinct":
            manually_distinct_pairs += 1
        elif decision == "quarantine":
            manually_quarantined_pairs += 1
            if left_node:
                manual_quarantine_nodes.add(left_node)
            if right_node:
                manual_quarantine_nodes.add(right_node)
            if left_node and right_node:
                uf.union(left_node, right_node)
        elif not decision:
            if left_unknown and right_node:
                unknown_candidate_quarantine_nodes.add(right_node)
            elif right_unknown and left_node:
                unknown_candidate_quarantine_nodes.add(left_node)

    members: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in known_development:
        members[uf.find("image:" + row["image_id"])].append(row)
    group_ids: dict[str, str] = {}
    for root, group_rows in members.items():
        source_groups = sorted({row.get("source_group_id", "") for row in group_rows})
        group_ids[root] = "splitgrp_" + hashlib.sha256("\n".join(source_groups).encode("utf-8")).hexdigest()[:16]

    hashes_in_old_test = {row.get("image_sha256", "") for row in rows if row.get("source_split") == "test"}
    hashes_in_unknown_lineage = {row.get("image_sha256", "") for row in rows if row.get("source_group_basis") == "unknown" or row.get("source_group_id") in {"", "unknown"}}
    all_hash_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        all_hash_counts[row.get("image_sha256", "")] += 1
    roots_for_hash: dict[str, set[str]] = defaultdict(set)
    for row in known_development:
        roots_for_hash[row.get("image_sha256", "")].add(uf.find("image:" + row["image_id"]))

    forced_quarantine_roots = {uf.find(node) for node in manual_quarantine_nodes if node in uf.parent}
    unknown_candidate_roots = {uf.find(node) for node in unknown_candidate_quarantine_nodes if node in uf.parent}
    forced_quarantine_roots.update(unknown_candidate_roots)
    exact_quarantine_roots: set[str] = set()
    for digest in hashes_in_old_test | hashes_in_unknown_lineage:
        exact_quarantine_roots.update(roots_for_hash.get(digest, set()))
    forced_quarantine_roots.update(exact_quarantine_roots)

    eligible_roots = [root for root in members if root not in forced_quarantine_roots]
    eligible_rows_count = sum(len(members[root]) for root in eligible_roots)
    if not eligible_roots:
        raise ValueError("Every known development group is quarantined; review data or grouping before splitting")
    if len(eligible_roots) < 2:
        raise ValueError("At least two independent known source groups are required for train/validation splitting")
    ordered_groups = list(eligible_roots)
    random.Random(seed).shuffle(ordered_groups)
    target = eligible_rows_count * validation_fraction
    val_roots: set[str] = set()
    val_count = 0
    for root in ordered_groups:
        if val_count >= target:
            break
        size = len(members[root])
        if abs(target - (val_count + size)) < abs(target - val_count):
            val_roots.add(root)
            val_count += size
    if not val_roots and len(ordered_groups) > 1:
        val_roots.add(min(ordered_groups, key=lambda key: abs(len(members[key]) - target)))
    if len(val_roots) == len(ordered_groups) and len(ordered_groups) > 1:
        val_roots.remove(max(val_roots, key=lambda key: len(members[key])))
    initial_split = {root: ("validation" if root in val_roots else "train") for root in eligible_roots}

    unresolved_cross_pairs: list[dict[str, str]] = []
    cross_roots_to_quarantine: set[str] = set()
    for pair in candidates:
        if (pair.get("review_decision") or "").strip().lower():
            continue
        left_root = uf.find("image:" + pair["image_id_a"]) if pair["image_id_a"] in source_node_by_id else None
        right_root = uf.find("image:" + pair["image_id_b"]) if pair["image_id_b"] in source_node_by_id else None
        if left_root in initial_split and right_root in initial_split and initial_split[left_root] != initial_split[right_root]:
            unresolved_cross_pairs.append(pair)
            cross_roots_to_quarantine.update((left_root, right_root))
    forced_quarantine_roots.update(cross_roots_to_quarantine)

    statuses_by_image: dict[str, set[str]] = defaultdict(set)
    for pair in candidates:
        left_id, right_id = pair["image_id_a"], pair["image_id_b"]
        decision = (pair.get("review_decision") or "").strip().lower()
        if decision == "confirmed_related":
            status = "manually_confirmed_related"
        elif decision == "reviewed_distinct":
            status = "manually_reviewed_distinct"
        elif decision == "quarantine":
            status = "manually_quarantined"
        elif pair in unresolved_cross_pairs:
            status = "unreviewed_cross_split_quarantined"
        else:
            status = "unreviewed_candidate"
        statuses_by_image[left_id].add(status)
        statuses_by_image[right_id].add(status)

    output_rows: list[dict[str, object]] = []
    quarantined_exact_duplicate_rows = 0
    quarantined_unknown_rows = 0
    for row in rows:
        updated = dict(row)
        updated["near_duplicate_review_status"] = ";".join(sorted(statuses_by_image.get(row.get("image_id", ""), set())))
        if row.get("source_split") == "test":
            updated["split"] = "quarantine"
            updated["split_group_id"] = ""
        elif row.get("source_split") in {"train", "valid"} and (row.get("source_group_basis") == "unknown" or row.get("source_group_id") in {"", "unknown"}):
            updated["split"] = "quarantine"
            updated["split_group_id"] = ""
            updated["exclusion_reason"] = "; ".join(filter(None, (row.get("exclusion_reason", ""), "unknown source lineage; not eligible for development split")))
            quarantined_unknown_rows += 1
        elif row.get("source_split") in {"train", "valid"}:
            root = uf.find("image:" + row["image_id"])
            updated["split_group_id"] = group_ids[root]
            if root in forced_quarantine_roots:
                updated["split"] = "quarantine"
                if root in exact_quarantine_roots:
                    if row.get("image_sha256") in hashes_in_old_test:
                        reason = "exact duplicate component also occurs in quarantined source test; annotation review required"
                        quarantined_exact_duplicate_rows += 1
                    else:
                        reason = "exact duplicate component includes unknown-lineage row; manual provenance review required"
                    updated["exclusion_reason"] = "; ".join(filter(None, (row.get("exclusion_reason", ""), reason)))
                elif root in cross_roots_to_quarantine:
                    updated["exclusion_reason"] = "; ".join(filter(None, (row.get("exclusion_reason", ""), "unreviewed pHash candidate would cross train/validation; manual review required")))
                elif root in unknown_candidate_roots:
                    updated["exclusion_reason"] = "; ".join(filter(None, (row.get("exclusion_reason", ""), "near-duplicate candidate involves unknown-lineage image; manual provenance review required")))
                else:
                    updated["exclusion_reason"] = "; ".join(filter(None, (row.get("exclusion_reason", ""), "manually selected near-duplicate component quarantined")))
            else:
                updated["split"] = initial_split[root]
        else:
            updated["split"] = "quarantine"
            updated["split_group_id"] = ""
        digest = row.get("image_sha256", "")
        updated["duplicate_component_id"] = "sha256:" + digest if all_hash_counts[digest] > 1 else ""
        output_rows.append(updated)

    extra_columns = ["split_group_id", "near_duplicate_review_status"]
    out_columns = columns + [column for column in extra_columns if column not in columns]
    write_csv(output, out_columns, output_rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    duplicate_splits: dict[str, set[str]] = defaultdict(set)
    for row in output_rows:
        if row.get("split_group_id") and row.get("split") in {"train", "validation"}:
            group_splits[str(row["split_group_id"])].add(str(row["split"]))
        if row.get("duplicate_component_id") and row.get("split") in {"train", "validation"}:
            duplicate_splits[str(row["duplicate_component_id"])].add(str(row["split"]))
    stats: dict[str, object] = {
        "seed": seed,
        "validation_fraction_target": validation_fraction,
        "known_development_rows_before_quarantine": len(known_development),
        "unknown_lineage_rows_quarantined": quarantined_unknown_rows,
        "groups_quarantined_due_to_unknown_lineage_candidates": len(unknown_candidate_roots),
        "exact_duplicate_development_rows_quarantined_due_to_old_test": quarantined_exact_duplicate_rows,
        "unreviewed_cross_split_candidate_pairs_quarantined": len(unresolved_cross_pairs),
        "unreviewed_cross_split_candidate_groups_quarantined": len(cross_roots_to_quarantine),
        "manually_confirmed_related_candidate_pairs": manually_related_pairs,
        "manually_reviewed_distinct_candidate_pairs": manually_distinct_pairs,
        "manually_quarantined_candidate_pairs": manually_quarantined_pairs,
        "source_test_rows_quarantined": sum(row.get("source_split") == "test" for row in rows),
        "known_source_groups": len(members),
        "train_rows": sum(row.get("split") == "train" for row in output_rows),
        "validation_rows": sum(row.get("split") == "validation" for row in output_rows),
        "quarantine_rows": sum(row.get("split") == "quarantine" for row in output_rows),
        "train_groups": sum("train" in split_set for split_set in group_splits.values()),
        "validation_groups": sum("validation" in split_set for split_set in group_splits.values()),
        "group_overlap": any(len(split_set) > 1 for split_set in group_splits.values()),
        "duplicate_component_overlap": any(len(split_set) > 1 for split_set in duplicate_splits.values()),
        "grouping_basis_counts": {basis: sum(row.get("source_group_basis") == basis for row in known_development) for basis in sorted({row.get("source_group_basis", "") for row in known_development})},
        "manual_review_decisions": sorted(REVIEW_DECISIONS),
        "unreviewed_candidate_policy": "pHash candidates remain unconfirmed; any candidate edge crossing proposed train/validation quarantines both endpoint source groups.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if stats["group_overlap"] or stats["duplicate_component_overlap"]:
        raise RuntimeError("Internal split-safety assertion failed: group or exact-duplicate overlap remains")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/derived/v1/manifest.csv"))
    parser.add_argument("--candidate-pairs", type=Path, default=None, help="Defaults to phash_candidates.csv beside the manifest; manually fill its review_decision column with confirmed_related, reviewed_distinct, or quarantine")
    parser.add_argument("--output", type=Path, default=Path("datasets/derived/v1/group_split_manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("datasets/derived/v1/group_split_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_group_splits(args.manifest, args.output, args.report, args.seed, args.validation_fraction, args.force, args.candidate_pairs)
    print(f"Development: {result['train_rows']} train / {result['validation_rows']} validation; quarantine {result['quarantine_rows']}")
    print(f"Groups: {result['train_groups']} train / {result['validation_groups']} validation; overlap={result['group_overlap']}; duplicate overlap={result['duplicate_component_overlap']}")
    print(f"Unreviewed cross-split candidate pairs quarantined: {result['unreviewed_cross_split_candidate_pairs_quarantined']}")


if __name__ == "__main__":
    main()
