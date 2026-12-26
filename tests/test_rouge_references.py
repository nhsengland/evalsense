"""Alternative reference answers through the Inspect ROUGE scorer."""

import asyncio
from dataclasses import replace
from typing import Any, cast
import unittest

from inspect_ai.scorer import Scorer, Target

from evalsense.evaluation.evaluators import RougeScoreCalculator, get_rouge_evaluator
from metric_fixtures import metric_backend
from test_bleu import state


class RougeReferenceTests(unittest.TestCase):
    def test_exact_alternative_in_either_order(self):
        with metric_backend("rouge"):
            scorer = cast(Scorer, get_rouge_evaluator().scorer)
            for answers in (["red", "blue"], ["blue", "red"]):
                with self.subTest(answers=answers):
                    result = asyncio.run(scorer(state("blue"), Target(answers)))
                    assert result is not None
                    self.assertEqual(
                        result.value, {"ROUGE-1": 1.0, "ROUGE-2": 0.0, "ROUGE-L": 1.0}
                    )

    def test_joined_text_is_not_an_answer(self):
        with metric_backend("rouge"):
            scorer = cast(Scorer, get_rouge_evaluator().scorer)
            result = asyncio.run(scorer(state("redblue"), Target(["red", "blue"])))
            assert result is not None
            self.assertEqual(
                result.value, {"ROUGE-1": 0.0, "ROUGE-2": 0.0, "ROUGE-L": 0.0}
            )

    def test_previous_scores_are_not_reused(self):
        with metric_backend("rouge"):
            current = get_rouge_evaluator()
            previous = replace(
                current, cache_parameters={"method": "rouge", "metrics": None}
            )
            self.assertNotEqual(previous.cache_key, current.cache_key)
            self.assertEqual(current.cache_key, get_rouge_evaluator().cache_key)

    def test_variants_can_select_different_references(self):
        # The reversed answer matches all unigrams. Only the second answer
        # contains a matching bigram and a two-token common subsequence.
        with metric_backend("rouge"):
            calculator = RougeScoreCalculator()
            for answers in (["d c b a", "a b x y"], ["a b x y", "d c b a"]):
                result = calculator.calculate(prediction="a b c d", reference=answers)
                self.assertEqual(
                    result.value, {"ROUGE-1": 1.0, "ROUGE-2": 1 / 3, "ROUGE-L": 0.5}
                )

    def test_single_and_multiple_answers_can_share_a_calculator(self):
        with metric_backend("rouge"):
            calculator = RougeScoreCalculator()
            first = calculator.calculate(prediction="a b", reference="a b")
            for reference in (["x y", "a b"], ["a b"], ["a b", "a b"]):
                result = asyncio.run(
                    calculator.calculate_async(prediction="a b", reference=reference)
                )
                self.assertEqual(result.model_dump(), first.model_dump())

    def test_malformed_alternatives_fail_without_disclosing_text(self):
        with metric_backend("rouge"):
            calculator = RougeScoreCalculator()
            for answers in ([], ["private", "  "], ["private", None]):
                with self.assertRaises(ValueError) as error:
                    calculator.calculate(prediction="x", reference=cast(Any, answers))
                self.assertNotIn("private", str(error.exception))
