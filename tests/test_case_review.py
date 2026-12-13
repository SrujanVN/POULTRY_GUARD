import sqlite3
import tempfile
import unittest

from poultryguard.database import DB


class CaseReviewTests(unittest.TestCase):
    def setUp(self):
        self.db = DB(":memory:")
        self.case_id = self.db.add_case(
            farm_id="Farm-A", house_id="House-1", posture="lying_left", score=0.8)

    def tearDown(self):
        self.db.close()

    def test_new_case_is_pending_and_not_a_confirmation(self):
        case = self.db.get_case(self.case_id)
        self.assertEqual(case["review_state"], "pending")
        self.assertIsNone(case["reviewed_by"])
        self.assertIsNone(case["reviewed_posture"])

    def test_operator_can_observe_or_reject_but_cannot_confirm(self):
        with self.assertRaises(PermissionError):
            self.db.record_case_review(self.case_id, "confirmed_mortality", "Operator", "operator")
        self.db.record_case_review(self.case_id, "under_observation", "Operator", "operator", "Check again")
        self.db.record_case_review(self.case_id, "false_alarm", "Operator", "operator", "Bird stood up")
        self.assertEqual(self.db.get_case(self.case_id)["review_state"], "false_alarm")
        with self.assertRaises(ValueError):
            self.db.record_case_review(self.case_id, "under_observation", "Operator", "operator", "Too late")

    def test_veterinarian_confirmation_is_audited_separately(self):
        self.db.record_case_review(self.case_id, "confirmed_mortality", "Dr. Vet", "vet", "Examined")
        case = self.db.get_case(self.case_id)
        self.assertEqual(case["review_state"], "confirmed_mortality")
        self.assertEqual(case["status"], "open")
        self.assertEqual(case["reviewed_by"], "Dr. Vet")
        self.assertEqual(self.db.actions_for(self.case_id)[0]["action"], "case_confirmed_mortality")

    def test_only_vet_or_admin_can_resolve_confirmed_case(self):
        self.db.record_case_review(self.case_id, "confirmed_mortality", "Dr. Vet", "vet", "Examined")
        with self.assertRaises(PermissionError):
            self.db.record_case_review(self.case_id, "resolved", "Operator", "operator", "Tried to resolve")
        self.db.record_case_review(self.case_id, "resolved", "Dr. Vet", "vet", "Reviewed and closed")
        self.assertEqual(self.db.get_case(self.case_id)["review_state"], "resolved")

    def test_review_requires_a_reason(self):
        with self.assertRaisesRegex(ValueError, "review note"):
            self.db.record_case_review(self.case_id, "false_alarm", "Operator", "operator", "  ")

    def test_only_vet_or_admin_can_set_training_posture_label(self):
        with self.assertRaises(PermissionError):
            self.db.record_posture_review(self.case_id, "lying_left", "Operator", "operator")
        with self.assertRaises(ValueError):
            self.db.record_posture_review(self.case_id, "invented_label", "Dr. Vet", "vet")
        self.db.record_posture_review(self.case_id, "lying_left", "Dr. Vet", "vet")
        case = self.db.curated_dataset_cases()[0]
        self.assertEqual(case["reviewed_posture"], "lying_left")
        self.assertEqual(case["posture"], "lying_left")  # prediction retained separately
        self.assertEqual(case["posture_reviewed_by"], "Dr. Vet")

    def test_sql_inputs_are_validated_and_foreign_keys_enabled(self):
        with self.assertRaises(ValueError):
            self.db.update_case(self.case_id, **{"status = 'closed' --": "x"})
        self.assertEqual(self.db.conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.add_action(999999, "invalid", "no matching case")


if __name__ == "__main__":
    unittest.main()
