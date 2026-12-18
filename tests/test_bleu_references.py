"""Group alternative references by prediction for sentence and corpus BLEU."""

from typing import cast
import unittest

from inspect_ai import score
from inspect_ai.scorer import Scorer

from evalsense.evaluation.evaluators import get_bleu_evaluator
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
