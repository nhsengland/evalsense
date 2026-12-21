"""Check the two directions of ternary evidence with hand-counted scores."""

import unittest

from test_qags import ternary


class TernaryEvidenceTests(unittest.TestCase):
    def test_omission_and_unsupported_detail_affect_opposite_ratios(self):
        # Two definite matches. Only the longer account answers the third question.
        partial = ["no", "yes", "unknown"]
        complete = ["no", "yes", "no"]
        omitted = ternary(partial, complete)
        added = ternary(complete, partial)
        self.assertEqual(
            omitted.value,
            {
                "fixture Coverage": 2 / 3,
                "fixture Groundedness": 1.0,
                "fixture Accuracy": 2 / 3,
            },
        )
        self.assertEqual(
            added.value,
            {
                "fixture Coverage": 1.0,
                "fixture Groundedness": 2 / 3,
                "fixture Accuracy": 2 / 3,
            },
        )

    def test_contradiction_counts_against_both_ratios(self):
        # The last pair agrees, but neither text supplies an answer.
        score = ternary(["no", "yes", "unknown"], ["no", "no", "unknown"])
        self.assertEqual(
            score.value,
            {
                "fixture Coverage": 0.5,
                "fixture Groundedness": 0.5,
                "fixture Accuracy": 2 / 3,
            },
        )
        assert score.explanation is not None
        self.assertIn("Coverage: 0.50 (1/2)", score.explanation)
        self.assertIn("Groundedness: 0.50 (1/2)", score.explanation)
        self.assertIn("Accuracy: 0.67 (2/3)", score.explanation)

    def test_empty_denominators_are_independent(self):
        for prediction, reference, counts in [
            ("unknown", "no", ("0/1", "0/0")),
            ("no", "unknown", ("0/0", "0/1")),
            ("unknown", "unknown", ("0/0", "0/0")),
        ]:
            with self.subTest(prediction=prediction, reference=reference):
                score = ternary([prediction], [reference])
                assert score.explanation is not None
                self.assertIn(f"Coverage: 0.00 ({counts[0]})", score.explanation)
                self.assertIn(f"Groundedness: 0.00 ({counts[1]})", score.explanation)
