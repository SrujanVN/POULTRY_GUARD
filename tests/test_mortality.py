import unittest

from poultryguard import config
from poultryguard.mortality import MortalityEngine, MortState


class MortalityEngineTests(unittest.TestCase):
    def setUp(self):
        self.settings = config.Settings(immobility_seconds=8, suspected_seconds=20)
        self.engine = MortalityEngine(self.settings)

    def test_active_and_short_immobility_are_not_suspected(self):
        self.assertEqual(
            self.engine.assess(1, 7.9, "lying_left", 0.8, 0.0, "A1").state,
            MortState.NORMAL,
        )
        self.assertEqual(
            self.engine.assess(1, 8, "standing_normal", 0.8, 0.0, "A1").state,
            MortState.ABNORMAL,
        )

    def test_suspicion_requires_duration_and_lying_heuristic(self):
        not_lying = self.engine.assess(1, 30, "standing_normal", 0.8, 0.0, "A1")
        lying = self.engine.assess(2, 20, "lying_left", 0.8, 0.0, "A1")
        self.assertEqual(not_lying.state, MortState.ABNORMAL)
        self.assertEqual(lying.state, MortState.SUSPECTED)

    def test_dead_class_is_only_a_suspicion_and_cases_open_once(self):
        assessment = self.engine.assess(3, 0, "standing_normal", 0.0, 0.0, "A1", is_dead_class=True)
        self.assertEqual(assessment.state, MortState.SUSPECTED)
        self.assertEqual(assessment.score, 1.0)
        self.assertTrue(self.engine.should_open_case(assessment))
        self.assertFalse(self.engine.should_open_case(assessment))
        repeated = self.engine.assess(3, 0, "standing_normal", 0.0, 0.0, "A1", is_dead_class=True)
        self.assertEqual(repeated.state, MortState.REPORTED)


if __name__ == "__main__":
    unittest.main()
