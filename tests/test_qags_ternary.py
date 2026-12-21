"""Check the two directions of ternary evidence with hand-counted scores."""

import itertools
import unittest

from test_qags import calculator, model_with, ternary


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


class QuestionPolarityTests(unittest.IsolatedAsyncioTestCase):
    async def test_reversing_each_question_preserves_the_scores(self):
        # Each tuple holds a question and the answers from prediction and reference.
        agreement = [
            ("Is the door open?", "**No**", "false"),
            ("Is the door closed?", "Yes.", "true"),
        ]
        contradiction = [
            ("Is the light on?", "yes", "no"),
            ("Is the light off?", "no", "yes"),
        ]
        extra_detail = [
            ("Is the gate locked?", "no", "unknown"),
            ("Is the gate unlocked?", "yes", "unknown"),
        ]
        for rows in itertools.product(agreement, contradiction, extra_detail):
            questions = "\n".join(row[0] for row in rows)
            with self.subTest(questions=questions):
                answers = [answer for row in rows for answer in row[1:]]
                # The shared question occurs in both sources, but is scored once.
                model = model_with(questions, rows[0][0], *answers)
                score = await calculator(model=model).calculate_async(
                    prediction="The door is closed, the light is on and the gate is unlocked.",
                    reference="The door is closed and the light is off.",
                )
                self.assertEqual(
                    score.value,
                    {
                        "fixture Coverage": 1 / 2,
                        "fixture Groundedness": 1 / 3,
                        "fixture Accuracy": 1 / 3,
                    },
                )
                assert score.metadata is not None
                self.assertIsNone(score.metadata["reference_answers"][-1])
                self.assertEqual(
                    score.metadata["question_filtering"]["retained_questions"], 3
                )
