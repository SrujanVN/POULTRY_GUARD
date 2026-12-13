import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from poultryguard.dataset import export_curated


class CuratedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = self.root / "evidence.jpg"
        cv2.imwrite(str(self.image), np.full((48, 64, 3), 90, dtype=np.uint8))

    def tearDown(self):
        self.temp.cleanup()

    def test_unreviewed_ai_posture_is_excluded(self):
        manifest = export_curated([{
            "id": 1, "snapshot_path": str(self.image), "posture": "lying_left",
            "review_state": "pending", "reviewed_posture": None,
        }], self.root / "export")
        self.assertEqual(manifest["sample_count"], 0)
        self.assertEqual(manifest["invalid_or_unreviewed_count"], 1)
        self.assertEqual(list((self.root / "export" / "images").glob("*")), [])

    def test_export_uses_reviewed_label_and_preserves_mortality_state(self):
        case = {
            "id": 7, "snapshot_path": str(self.image), "posture": "lying_left",
            "reviewed_posture": "standing_normal", "posture_reviewed_by": "Dr. Vet",
            "posture_reviewed_at": 123.0, "review_state": "false_alarm",
            "score": 0.84, "farm_id": "Farm-A", "house_id": "House-1", "zone": "B2",
            "age_days": 18, "detected_time": "09:30:00",
        }
        out = self.root / "export"
        manifest = export_curated([case], out)
        self.assertEqual(manifest["sample_count"], 1)
        row = manifest["samples"][0]
        self.assertEqual(row["reviewed_posture"], "standing_normal")
        self.assertEqual(row["ai_posture_prediction"], "lying_left")
        self.assertEqual(row["mortality_review_state"], "false_alarm")
        self.assertFalse(row["mortality_confirmed"])
        self.assertTrue((out / row["image"]).is_file())
        self.assertEqual((out / row["label_file"]).read_text(encoding="utf-8").strip(), "standing_normal")
        with (out / "labels.csv").open(encoding="utf-8-sig") as csv_file:
            csv_rows = list(csv.DictReader(csv_file))
        self.assertEqual(csv_rows[0]["reviewed_posture"], "standing_normal")
        saved_manifest = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_manifest["samples"][0]["source_case_ids"], [7])

    def test_identical_image_and_label_are_deduplicated_with_traceability(self):
        base = {"snapshot_path": str(self.image), "reviewed_posture": "lying_left",
                "posture_reviewed_by": "Dr. Vet", "review_state": "confirmed_mortality"}
        manifest = export_curated([{**base, "id": 10}, {**base, "id": 11}], self.root / "export")
        self.assertEqual(manifest["sample_count"], 1)
        self.assertEqual(manifest["duplicate_case_count"], 1)
        self.assertEqual(manifest["samples"][0]["source_case_ids"], [10, 11])


if __name__ == "__main__":
    unittest.main()
