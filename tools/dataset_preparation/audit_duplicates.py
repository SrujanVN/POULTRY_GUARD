"""Find exact image duplicates and unreviewed perceptual-hash candidates."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    from .common import load_manifest, sha256_file, write_csv
except ImportError:  # direct script execution
    from common import load_manifest, sha256_file, write_csv


def phash64(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image decode failed: {path}")
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].flatten()
    median = statistics.median(float(value) for value in low[1:])
    bits = 0
    for value in low:
        bits = (bits << 1) | int(float(value) > median)
    return bits


def audit_duplicates(manifest: Path, dataset_root: Path, out_dir: Path, threshold: int = 4, force: bool = False) -> dict[str, int]:
    dataset_root = dataset_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [out_dir / "exact_duplicates.csv", out_dir / "exact_duplicate_components.csv", out_dir / "phash_candidates.csv", out_dir / "phash_values.csv"]
    if not force and any(path.exists() for path in outputs):
        raise FileExistsError("Duplicate audit output exists; pass --force to replace generated audit files")
    saved_reviews: dict[tuple[str, str], dict[str, str]] = {}
    previous_candidates = out_dir / "phash_candidates.csv"
    if force and previous_candidates.exists():
        with previous_candidates.open("r", encoding="utf-8-sig", newline="") as stream:
            for previous in csv.DictReader(stream):
                decision = (previous.get("review_decision") or "").strip()
                if decision:
                    key = tuple(sorted((previous.get("image_id_a", ""), previous.get("image_id_b", ""))))
                    saved_reviews[key] = {field: previous.get(field, "") for field in ("review_decision", "reviewer", "review_notes")}
    _, rows = load_manifest(manifest)
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    hashes: dict[str, int] = {}
    resolved: list[dict[str, object]] = []
    for row in rows:
        path = (dataset_root / row["image_path"]).resolve()
        try:
            path.relative_to(dataset_root)
        except ValueError as exc:
            raise ValueError(f"Manifest image path escapes dataset root: {row['image_path']}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {path}")
        digest = sha256_file(path)
        by_hash[digest].append(row)
        phash = phash64(path)
        hashes[row["image_id"]] = phash
        resolved.append({**row, "_path": path, "_hash": digest, "_phash": phash})
    exact_pairs: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    for digest, members in sorted(by_hash.items()):
        if len(members) < 2:
            continue
        component_id = "sha256:" + digest
        for row in members:
            component_rows.append({"image_id": row["image_id"], "image_path": row["image_path"], "image_sha256": digest, "duplicate_component_id": component_id, "source_split": row.get("source_split", "")})
        for index, left in enumerate(members):
            for right in members[index + 1:]:
                exact_pairs.append({"image_id_a": left["image_id"], "image_path_a": left["image_path"], "split_a": left.get("source_split", ""), "image_id_b": right["image_id"], "image_path_b": right["image_path"], "split_b": right.get("source_split", ""), "image_sha256": digest, "confirmed": "exact_byte_hash"})
    candidates: list[dict[str, object]] = []
    for i, left in enumerate(resolved):
        for right in resolved[i + 1:]:
            if left["_hash"] == right["_hash"]:
                continue  # confirmed exact duplicates are reported separately, not as candidates
            distance = int((left["_phash"] ^ right["_phash"]).bit_count())
            if distance <= threshold:
                key = tuple(sorted((left["image_id"], right["image_id"])))
                review = saved_reviews.get(key, {})
                candidates.append({"image_id_a": left["image_id"], "image_path_a": left["image_path"], "split_a": left.get("source_split", ""), "image_id_b": right["image_id"], "image_path_b": right["image_path"], "split_b": right.get("source_split", ""), "phash_distance": distance, "review_status": "manually_reviewed" if review else "unreviewed_candidate_only", "confirmed_duplicate": "no", "review_decision": review.get("review_decision", ""), "reviewer": review.get("reviewer", ""), "review_notes": review.get("review_notes", "")})
    exact_columns = ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "image_sha256", "confirmed"]
    write_csv(outputs[0], exact_columns, exact_pairs)
    write_csv(outputs[1], ["image_id", "image_path", "image_sha256", "duplicate_component_id", "source_split"], component_rows)
    write_csv(outputs[2], ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "phash_distance", "review_status", "confirmed_duplicate", "review_decision", "reviewer", "review_notes"], candidates)
    write_csv(outputs[3], ["image_id", "image_path", "phash64", "image_sha256"], [{"image_id": row["image_id"], "image_path": row["image_path"], "phash64": f"{hashes[row['image_id']]:016x}", "image_sha256": row["_hash"]} for row in resolved])
    return {"images": len(resolved), "exact_pairs": len(exact_pairs), "exact_components": len(component_rows), "phash_candidates": len(candidates), "cross_split_phash_candidates": sum(pair["split_a"] != pair["split_b"] for pair in candidates)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/derived/v1/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/broiler-chicken-hh3fw"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/derived/v1"))
    parser.add_argument("--threshold", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = audit_duplicates(args.manifest, args.dataset_root, args.out_dir, args.threshold, args.force)
    print(f"Scanned {result['images']} images; exact duplicate pairs: {result['exact_pairs']}")
    print(f"Unreviewed pHash candidates (distance <= {args.threshold}): {result['phash_candidates']} (cross-split {result['cross_split_phash_candidates']})")


if __name__ == "__main__":
    main()
