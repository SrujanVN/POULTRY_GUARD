"""Read-only integrity verifier for datasets/derived/v2_exploratory."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "datasets" / "derived" / "v1"
V2 = ROOT / "datasets" / "derived" / "v2_exploratory"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    m = rows(V2 / "manifest.csv")
    splits = rows(V2 / "split_manifest.csv")
    excluded = rows(V2 / "exclusion_report.csv")
    assert len(m) == len(splits) == 1974
    assert len(excluded) == 624
    assert len({r["image_id"] for r in m + excluded}) == 2598
    assert not ({r["image_id"] for r in m} & {r["image_id"] for r in excluded})
    assert Counter(r["split"] for r in m) == {"train": 1623, "validation": 351}
    assert all(r["source_split"] != "test" for r in m)
    assert Counter(r["exclusion_reason_v2"] for r in excluded) == {
        "empty_label": 87, "not_development_split:quarantine": 537}
    assert sum(r["source_split"] == "test" for r in excluded) == 259
    groups = {s: {r["split_group_id"] for r in m if r["split"] == s}
              for s in ("train", "validation")}
    assert not groups["train"] & groups["validation"]

    by_id = {r["image_id"]: r for r in m}
    for row in m:
        for key, hash_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            p = V2 / row[key]
            assert p.is_file() and digest(p) == row[hash_key], (row["image_id"], key)
        label = (V2 / row["label_path"]).read_text(encoding="utf-8").strip()
        assert label
        assert len(label.splitlines()) == int(row["box_count"])

    candidates = rows(V1 / "phash_candidates.csv")
    source_ids = {r["image_id"] for r in rows(V1 / "manifest.csv")}
    unresolved_cross = []
    for pair in candidates:
        decision = (pair.get("review_decision") or "").strip()
        assert pair["image_id_a"] in source_ids and pair["image_id_b"] in source_ids
        assert pair["image_id_a"] != pair["image_id_b"]
        assert (pair.get("confirmed_duplicate") or "").strip().lower() != "yes"
        if decision == "confirmed_related":
            a, b = by_id.get(pair["image_id_a"]), by_id.get(pair["image_id_b"])
            assert a is None or b is None or (
                a["split"] == b["split"] and a["split_group_id"] == b["split_group_id"]
            )
        if decision not in {"confirmed_related", "reviewed_distinct", "quarantine"}:
            a, b = by_id.get(pair["image_id_a"]), by_id.get(pair["image_id_b"])
            if a and b and {a["split"], b["split"]} == {"train", "validation"}:
                unresolved_cross.append((a["image_id"], b["image_id"]))
    assert not unresolved_cross

    exact = rows(V1 / "exact_duplicate_components.csv")
    exact_ids = {r["image_id"] for r in exact}
    excluded_ids = {r["image_id"] for r in excluded}
    assert len(exact) == 2 and exact_ids <= excluded_ids
    assert all(not r.get("confirmed_duplicate", "").lower() == "yes" for r in candidates)

    listed = {}
    for line in (V2 / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        checksum, rel = line.split("  ", 1)
        listed[rel] = checksum
        assert (V2 / rel).is_file() and digest(V2 / rel) == checksum, rel
    actual = {p.relative_to(V2).as_posix() for p in V2.rglob("*") if p.is_file() and p.name != "checksums.sha256"}
    assert actual == set(listed), (actual - set(listed), set(listed) - actual)
    report = {
        "status": "PASS", "source_rows_reconciled": len(m) + len(excluded),
        "included": dict(Counter(r["split"] for r in m)), "excluded": len(excluded),
        "source_test_included": 0, "blank_development_excluded": 87,
        "source_test_quarantined": 259,
        "quarantine_excluded": 537, "train_groups": len(groups["train"]),
        "validation_groups": len(groups["validation"]), "group_overlap": 0,
        "candidate_pairs": len(candidates), "unresolved_phash_cross_split": 0,
        "exact_duplicate_members_quarantined": len(exact_ids),
        "checksummed_files": len(listed),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
