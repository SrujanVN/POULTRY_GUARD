from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.dataset_preparation.audit_duplicates import audit_duplicates
from tools.dataset_preparation.build_group_splits import build_group_splits
from tools.dataset_preparation.build_manifest import build_manifest
from tools.dataset_preparation.common import load_manifest
from tools.dataset_preparation.dataset_report import make_report
from tools.dataset_preparation.validate_manifest import validate_manifest


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "gel"
        for split in ("train", "valid", "test"):
            (self.data / split / "images").mkdir(parents=True)
            (self.data / split / "labels").mkdir(parents=True)
        (self.data / "data.yaml").write_text("nc: 1\nnames: ['chicken']\n", encoding="utf-8")
        self._add("train", "rpi_20240513_0845_cam_1_secs_01.jpg", 10)
        self._add("train", "rpi_20240515_0845_cam_3_secs_01.jpg", 20)
        self._add("valid", "rpi_20240514_0845_cam_2_secs_01.jpg", 30)
        # Exact pixels across train/test with different filenames.
        self._add("test", "rpicam_1_240513084506.jpg", 10)
        self.out = self.root / "derived" / "v1"
        self.manifest = self.out / "manifest.csv"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _add(self, split: str, name: str, value: int) -> None:
        image = np.full((32, 40, 3), value, dtype=np.uint8)
        image[4:12, 5:15] = min(255, value + 80)
        image_path = self.data / split / "images" / name
        self.assertTrue(cv2.imwrite(str(image_path), image))
        label = self.data / split / "labels" / (Path(name).stem + ".txt")
        label.write_text("" if name.endswith("secs_02.jpg") else "0 0.5 0.5 0.2 0.3\n", encoding="utf-8")

    def _manifest_and_candidates(self) -> list[dict[str, str]]:
        build_manifest(self.data, self.manifest)
        audit_duplicates(self.manifest, self.data, self.out)
        columns, pairs = self._read_csv(self.out / "phash_candidates.csv")
        for pair in pairs:
            pair["review_decision"] = "reviewed_distinct"
            pair["reviewer"] = "unit-test"
        self._write_csv(self.out / "phash_candidates.csv", columns, pairs)
        return load_manifest(self.manifest)[1]

    @staticmethod
    def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            return list(reader.fieldnames or []), list(reader)

    @staticmethod
    def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_manifest_and_validation_pass_for_current_schema(self) -> None:
        rows = build_manifest(self.data, self.manifest)
        self.assertEqual(len(rows), 4)
        test_row = next(row for row in rows if row["source_split"] == "test")
        self.assertEqual(test_row["split"], "quarantine")
        self.assertEqual(test_row["source_group_basis"], "date_camera_proxy")
        self.assertEqual(test_row["parent_image_id"], "")
        self.assertIn("lineage unknown", test_row["provenance"])
        self.assertTrue(validate_manifest(self.manifest, self.data, self.out)["valid"])

    def test_unknown_lineage_is_quarantined(self) -> None:
        self._add("train", "unparseable_frame.jpg", 60)
        self._manifest_and_candidates()
        stats = build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json", seed=5)
        _, rows = load_manifest(self.out / "split.csv")
        unknown = next(row for row in rows if row["image_path"].endswith("unparseable_frame.jpg"))
        self.assertEqual(unknown["source_group_id"], "unknown")
        self.assertEqual(unknown["source_group_basis"], "unknown")
        self.assertEqual(unknown["split"], "quarantine")
        self.assertEqual(stats["unknown_lineage_rows_quarantined"], 1)

    def test_known_group_is_quarantined_when_candidate_touches_unknown_lineage(self) -> None:
        self._add("valid", "unparseable_valid_frame.jpg", 60)
        self._add("valid", "rpi_20240518_0845_cam_4_secs_01.jpg", 40)
        rows = build_manifest(self.data, self.manifest)
        known = next(row for row in rows if row["source_split"] == "train" and "cam_3" in row["image_path"])
        unknown = next(row for row in rows if row["source_group_basis"] == "unknown")
        columns = ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "phash_distance", "review_status", "confirmed_duplicate", "review_decision", "reviewer", "review_notes"]
        pair = {"image_id_a": known["image_id"], "image_path_a": known["image_path"], "split_a": "train", "image_id_b": unknown["image_id"], "image_path_b": unknown["image_path"], "split_b": "valid", "phash_distance": "1", "review_status": "unreviewed_candidate_only", "confirmed_duplicate": "no", "review_decision": "", "reviewer": "", "review_notes": ""}
        self._write_csv(self.out / "phash_candidates.csv", columns, [pair])
        stats = build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json", seed=11)
        _, split_rows = load_manifest(self.out / "split.csv")
        known_after = next(row for row in split_rows if row["image_id"] == known["image_id"])
        unknown_after = next(row for row in split_rows if row["image_id"] == unknown["image_id"])
        self.assertEqual(known_after["split"], "quarantine")
        self.assertEqual(unknown_after["split"], "quarantine")
        self.assertEqual(stats["groups_quarantined_due_to_unknown_lineage_candidates"], 1)

    def test_exact_duplicate_spanning_train_test_quarantines_component(self) -> None:
        self._manifest_and_candidates()
        build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json")
        _, rows = load_manifest(self.out / "split.csv")
        exact_rows = [row for row in rows if row["image_sha256"] == next(r["image_sha256"] for r in rows if r["source_split"] == "test")]
        self.assertEqual(len(exact_rows), 2)
        self.assertTrue(all(row["split"] == "quarantine" for row in exact_rows))
        self.assertEqual(len({row["duplicate_component_id"] for row in exact_rows}), 1)

    def test_exact_duplicate_spanning_train_validation_stays_together(self) -> None:
        # Clone a training image into validation, and add a second independent valid group.
        self._add("valid", "rpi_20240517_0845_cam_5_secs_01.jpg", 20)
        self._add("valid", "rpi_20240518_0845_cam_4_secs_01.jpg", 40)
        rows = self._manifest_and_candidates()
        source = next(row for row in rows if row["source_split"] == "train" and row["image_path"].endswith("cam_3_secs_01.jpg"))
        target = next(row for row in rows if row["source_split"] == "valid" and row["image_path"].endswith("cam_5_secs_01.jpg"))
        columns, pairs = self._read_csv(self.out / "phash_candidates.csv")
        pairs = [pair for pair in pairs if {pair["image_id_a"], pair["image_id_b"]} != {source["image_id"], target["image_id"]}]
        self._write_csv(self.out / "phash_candidates.csv", columns, pairs)
        build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json", seed=13)
        _, split_rows = load_manifest(self.out / "split.csv")
        duplicate_rows = [row for row in split_rows if row["image_sha256"] == source["image_sha256"]]
        self.assertEqual(len(duplicate_rows), 2)
        self.assertEqual(duplicate_rows[0]["split"], duplicate_rows[1]["split"])
        self.assertNotEqual(duplicate_rows[0]["split"], "quarantine")
        self.assertFalse(json_load(self.out / "split.json")["duplicate_component_overlap"])

    def test_unreviewed_near_candidate_crossing_splits_quarantines_both_groups(self) -> None:
        rows = build_manifest(self.data, self.manifest)
        left = next(row for row in rows if row["source_split"] == "train" and "cam_3" in row["image_path"])
        right = next(row for row in rows if row["source_split"] == "valid")
        columns = ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "phash_distance", "review_status", "confirmed_duplicate", "review_decision", "reviewer", "review_notes"]
        pair = {"image_id_a": left["image_id"], "image_path_a": left["image_path"], "split_a": "train", "image_id_b": right["image_id"], "image_path_b": right["image_path"], "split_b": "valid", "phash_distance": "2", "review_status": "unreviewed_candidate_only", "confirmed_duplicate": "no", "review_decision": "", "reviewer": "", "review_notes": ""}
        self._write_csv(self.out / "phash_candidates.csv", columns, [pair])
        stats = build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json", seed=22, validation_fraction=0.5)
        _, split_rows = load_manifest(self.out / "split.csv")
        for image_id in (left["image_id"], right["image_id"]):
            row = next(item for item in split_rows if item["image_id"] == image_id)
            self.assertEqual(row["split"], "quarantine")
            self.assertIn("unreviewed_cross_split_quarantined", row["near_duplicate_review_status"])
        self.assertEqual(stats["unreviewed_cross_split_candidate_pairs_quarantined"], 1)
        self.assertEqual(stats["manually_confirmed_related_candidate_pairs"], 0)

    def test_manual_confirmed_related_candidates_join_groups(self) -> None:
        self._add("valid", "rpi_20240518_0845_cam_4_secs_01.jpg", 40)
        rows = build_manifest(self.data, self.manifest)
        left = next(row for row in rows if row["source_split"] == "train" and "cam_3" in row["image_path"])
        right = next(row for row in rows if row["source_split"] == "valid")
        columns = ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "phash_distance", "review_status", "confirmed_duplicate", "review_decision", "reviewer", "review_notes"]
        pair = {"image_id_a": left["image_id"], "image_path_a": left["image_path"], "split_a": "train", "image_id_b": right["image_id"], "image_path_b": right["image_path"], "split_b": "valid", "phash_distance": "2", "review_status": "unreviewed_candidate_only", "confirmed_duplicate": "no", "review_decision": "confirmed_related", "reviewer": "human-reviewer", "review_notes": "same source recording"}
        self._write_csv(self.out / "phash_candidates.csv", columns, [pair])
        split_path, split_report = self.out / "split.csv", self.out / "split.json"
        stats = build_group_splits(self.manifest, split_path, split_report, seed=7)
        _, split_rows = load_manifest(self.out / "split.csv")
        pair_rows = [next(row for row in split_rows if row["image_id"] == image_id) for image_id in (left["image_id"], right["image_id"])]
        self.assertEqual(pair_rows[0]["split"], pair_rows[1]["split"])
        self.assertEqual(stats["manually_confirmed_related_candidate_pairs"], 1)
        summary, _ = make_report(self.manifest, self.out, split_path, None, split_report)
        self.assertEqual(summary["manually_confirmed_near_duplicate_pairs"], 1)

    def test_manual_quarantine_decision_quarantines_whole_source_groups(self) -> None:
        self._add("valid", "rpi_20240518_0845_cam_4_secs_01.jpg", 40)
        self._add("train", "rpi_20240519_0845_cam_6_secs_01.jpg", 50)
        rows = build_manifest(self.data, self.manifest)
        left = next(row for row in rows if row["source_split"] == "train" and "cam_3" in row["image_path"])
        right = next(row for row in rows if row["source_split"] == "valid")
        columns = ["image_id_a", "image_path_a", "split_a", "image_id_b", "image_path_b", "split_b", "phash_distance", "review_status", "confirmed_duplicate", "review_decision", "reviewer", "review_notes"]
        pair = {"image_id_a": left["image_id"], "image_path_a": left["image_path"], "split_a": "train", "image_id_b": right["image_id"], "image_path_b": right["image_path"], "split_b": "valid", "phash_distance": "2", "review_status": "manually_reviewed", "confirmed_duplicate": "no", "review_decision": "quarantine", "reviewer": "human-reviewer", "review_notes": "cannot resolve source"}
        self._write_csv(self.out / "phash_candidates.csv", columns, [pair])
        stats = build_group_splits(self.manifest, self.out / "split.csv", self.out / "split.json", seed=8)
        _, split_rows = load_manifest(self.out / "split.csv")
        for image_id in (left["image_id"], right["image_id"]):
            self.assertEqual(next(row for row in split_rows if row["image_id"] == image_id)["split"], "quarantine")
        self.assertEqual(stats["manually_quarantined_candidate_pairs"], 1)

    def test_seed_produces_reproducible_split(self) -> None:
        self._manifest_and_candidates()
        build_group_splits(self.manifest, self.out / "a.csv", self.out / "a.json", seed=2026)
        build_group_splits(self.manifest, self.out / "b.csv", self.out / "b.json", seed=2026)
        _, a_rows = load_manifest(self.out / "a.csv")
        _, b_rows = load_manifest(self.out / "b.csv")
        self.assertEqual({row["image_id"]: row["split"] for row in a_rows}, {row["image_id"]: row["split"] for row in b_rows})

    def test_phash_candidate_is_never_auto_confirmed(self) -> None:
        build_manifest(self.data, self.manifest)
        with patch("tools.dataset_preparation.audit_duplicates.phash64", return_value=123):
            stats = audit_duplicates(self.manifest, self.data, self.out)
        _, candidates = self._read_csv(self.out / "phash_candidates.csv")
        self.assertGreater(stats["phash_candidates"], 0)
        self.assertTrue(all(row["confirmed_duplicate"] == "no" for row in candidates))
        self.assertTrue(all(row["review_status"] == "unreviewed_candidate_only" for row in candidates))
        columns, candidates = self._read_csv(self.out / "phash_candidates.csv")
        candidates[0]["review_decision"] = "reviewed_distinct"
        candidates[0]["reviewer"] = "test-reviewer"
        self._write_csv(self.out / "phash_candidates.csv", columns, candidates)
        with patch("tools.dataset_preparation.audit_duplicates.phash64", return_value=123):
            audit_duplicates(self.manifest, self.data, self.out, force=True)
        _, candidates = self._read_csv(self.out / "phash_candidates.csv")
        reviewed = next(row for row in candidates if row["reviewer"] == "test-reviewer")
        self.assertEqual(reviewed["review_decision"], "reviewed_distinct")

    def test_duplicate_audit_rejects_manifest_path_traversal(self) -> None:
        build_manifest(self.data, self.manifest)
        columns, rows = load_manifest(self.manifest)
        rows[0]["image_path"] = "../../outside.jpg"
        self._write_csv(self.manifest, columns, rows)
        with self.assertRaisesRegex(ValueError, "escapes dataset root"):
            audit_duplicates(self.manifest, self.data, self.out)

    def test_invalid_yolo_coordinates_are_rejected(self) -> None:
        label = self.data / "train" / "labels" / "rpi_20240515_0845_cam_3_secs_01.txt"
        label.write_text("0 1.5 0.5 0.2 0.3\n", encoding="utf-8")
        build_manifest(self.data, self.manifest)
        result = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(result["valid"])
        self.assertTrue(any("normalized range" in error["issue"] for error in result["errors"]))

    def test_missing_label_is_not_treated_as_empty(self) -> None:
        (self.data / "train" / "labels" / "rpi_20240515_0845_cam_3_secs_01.txt").unlink()
        rows = build_manifest(self.data, self.manifest)
        missing = next(row for row in rows if row["image_path"].endswith("cam_3_secs_01.jpg"))
        self.assertEqual(missing["annotation_status"], "unlabeled")
        self.assertEqual(missing["label_path"], "")
        self.assertTrue(validate_manifest(self.manifest, self.data, self.out)["valid"])
        columns, manifest_rows = load_manifest(self.manifest)
        next(row for row in manifest_rows if row["image_id"] == missing["image_id"])["annotation_status"] = "empty"
        self._write_csv(self.manifest, columns, manifest_rows)
        invalid = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(invalid["valid"])
        next(row for row in manifest_rows if row["image_id"] == missing["image_id"])["annotation_status"] = "unlabeled"
        next(row for row in manifest_rows if row["image_id"] == missing["image_id"])["label_sha256"] = "f" * 64
        self._write_csv(self.manifest, columns, manifest_rows)
        invalid_hash = validate_manifest(self.manifest, self.data, self.out)
        self.assertTrue(any(error["field"] == "label_sha256" for error in invalid_hash["errors"]))

    def test_invalid_image_is_rejected(self) -> None:
        image_path = self.data / "train" / "images" / "rpi_20240515_0845_cam_3_secs_01.jpg"
        image_path.write_bytes(b"not an image")
        build_manifest(self.data, self.manifest)
        result = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(result["valid"])
        self.assertTrue(any("decode failed" in error["issue"] for error in result["errors"]))

    def test_image_and_label_path_traversal_are_rejected(self) -> None:
        build_manifest(self.data, self.manifest)
        columns, rows = load_manifest(self.manifest)
        rows[0]["image_path"] = "../../outside.jpg"
        rows[0]["label_path"] = "../../outside.txt"
        self._write_csv(self.manifest, columns, rows)
        result = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(result["valid"])
        fields = {error["field"] for error in result["errors"]}
        self.assertIn("image_path", fields)
        self.assertIn("label_path", fields)

    def test_whitespace_label_cannot_be_marked_annotated(self) -> None:
        label = self.data / "train" / "labels" / "rpi_20240515_0845_cam_3_secs_01.txt"
        label.write_text("   \n \t\n", encoding="utf-8")
        build_manifest(self.data, self.manifest)
        result = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(result["valid"])
        self.assertTrue(any("requires at least one valid box" in error["issue"] for error in result["errors"]))

    def test_duplicate_ids_and_paths_are_rejected(self) -> None:
        build_manifest(self.data, self.manifest)
        columns, rows = load_manifest(self.manifest)
        rows[1]["image_id"] = rows[0]["image_id"]
        rows[1]["image_path"] = rows[0]["image_path"]
        rows[1]["label_path"] = rows[0]["label_path"]
        self._write_csv(self.manifest, columns, rows)
        result = validate_manifest(self.manifest, self.data, self.out)
        fields = {error["field"] for error in result["errors"]}
        self.assertTrue({"image_id", "image_path", "label_path"}.issubset(fields))

    def test_image_checksum_mismatch_is_rejected(self) -> None:
        build_manifest(self.data, self.manifest)
        columns, rows = load_manifest(self.manifest)
        rows[0]["image_sha256"] = "0" * 64
        self._write_csv(self.manifest, columns, rows)
        result = validate_manifest(self.manifest, self.data, self.out)
        self.assertFalse(result["valid"])
        self.assertTrue(any(error["field"] == "image_sha256" for error in result["errors"]))

    def test_report_distinguishes_provenance_and_duplicate_states(self) -> None:
        self._manifest_and_candidates()
        build_group_splits(self.manifest, self.out / "group_split_manifest.csv", self.out / "group_split_report.json")
        validation = validate_manifest(self.manifest, self.data, self.out)
        summary, markdown = make_report(self.manifest, self.out, self.out / "group_split_manifest.csv", self.out / "manifest_validation.json", self.out / "group_split_report.json")
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["confirmed_exact_duplicate_pairs"], 1)
        self.assertEqual(summary["unknown_lineage_images"], 0)
        self.assertFalse(summary["group_split_overlap"])
        self.assertIn("Manually confirmed", markdown)
        self.assertEqual(validation["error_count"], 0)


def json_load(path: Path) -> dict[str, object]:
    import json
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
