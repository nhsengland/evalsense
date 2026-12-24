"""Alternative reference answers through the Inspect ROUGE scorer."""

import asyncio
from dataclasses import replace
from typing import cast
import unittest

from inspect_ai.scorer import Scorer, Target

from evalsense.evaluation.evaluators import get_rouge_evaluator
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
