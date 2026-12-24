"""Group alternative references by prediction for sentence and corpus BLEU."""

import math
from typing import Any, cast
import unittest

from inspect_ai import score
from inspect_ai.scorer import SampleScore, Scorer

from evalsense.evaluation.evaluators import (
    BleuScoreCalculator,
    bleu_metric,
    get_bleu_evaluator,
)
from metric_fixtures import metric_backend
from test_bleu import source_log

MATCH = "one two three four"
OTHER = "five six seven eight"


class BleuReferenceTests(unittest.TestCase):
    def test_exact_alternative_in_a_mixed_corpus(self):
        with metric_backend("bleu"):
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            for index in (0, 1):
                for answers in ([OTHER, MATCH], [MATCH, OTHER]):
                    with self.subTest(index=index, answers=answers):
                        log = source_log([(MATCH, MATCH), (MATCH, MATCH)])
                        assert log.samples
                        log.samples[index].target = answers
                        scored = score(log, scorer)
                        assert scored.samples and scored.results
                        sample = scored.samples[index]
                        assert sample.scores
                        sentence = sample.scores["Sentence BLEU"]
                        self.assertEqual(sentence.value, 1.0)
                        assert sentence.metadata
                        self.assertEqual(sentence.metadata["reference"], answers)
                        metric = scored.results.scores[0].metrics["BLEU (corpus)"]
                        self.assertEqual(metric.value, 1.0)

    def test_different_answers_can_supply_different_matching_ngrams(self):
        # Together these references cover both four-grams. Neither does alone.
        with metric_backend("bleu"):
            calculator = BleuScoreCalculator()
            result = calculator.calculate(
                prediction="a b c d e", reference=["a b c d x", "y b c d e"]
            )
            self.assertEqual(result.value, 1.0)
            self.assertEqual(bleu_metric()([SampleScore(score=result)]), 1.0)

    def test_clipping_uses_the_maximum_count_across_answers(self):
        # The same run of four a's appears twice. Its counts only apply once.
        # Modified precisions are 4/5, 3/4, 2/3, 1/2. Lengths agree.
        with metric_backend("bleu"):
            result = BleuScoreCalculator().calculate(
                prediction="a a a a a", reference=["a a a a x", "y a a a a"]
            )
            expected = (1 / 5) ** 0.25
            self.assertAlmostEqual(cast(float, result.value), expected, places=12)
            corpus = bleu_metric()([SampleScore(score=result)])
            self.assertAlmostEqual(cast(float, corpus), expected, places=12)

    def test_brevity_penalty_uses_one_shortest_reference_per_prediction(self):
        with metric_backend("bleu"):
            calculator = BleuScoreCalculator()
            alternatives = [MATCH + " five six seven eight", MATCH + " five"]
            first = calculator.calculate(prediction=MATCH, reference=alternatives)
            second = calculator.calculate(prediction=OTHER, reference=OTHER)
            alternatives.clear()
            self.assertAlmostEqual(
                cast(float, first.value), math.exp(1 - 5 / 4), places=12
            )
            corpus = bleu_metric()([SampleScore(score=s) for s in (first, second)])
            self.assertAlmostEqual(cast(float, corpus), math.exp(1 - 9 / 8), places=12)

    def test_invalid_alternatives_are_rejected_at_both_scoring_stages(self):
        with metric_backend("bleu"):
            calculator = BleuScoreCalculator()
            sample = calculator.calculate(prediction=MATCH, reference=MATCH)
            assert sample.metadata
            for invalid in ([], [""], [MATCH, " "], [MATCH, None], [[MATCH]]):
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "reference"):
                        calculator.calculate(
                            prediction=MATCH, reference=cast(Any, invalid)
                        )
                    sample.metadata["reference"] = invalid
                    with self.assertRaisesRegex(ValueError, "reference"):
                        bleu_metric()([SampleScore(score=sample)])
