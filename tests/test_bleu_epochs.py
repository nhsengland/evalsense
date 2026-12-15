"""Exercise corpus aggregation through Inspect with the pinned BLEU backend."""

import unittest
from typing import cast

from inspect_ai import score
from inspect_ai.log import EvalLog
from inspect_ai.scorer import Scorer

from evalsense.evaluation.evaluators import bleu_epochs, get_bleu_evaluator
from metric_fixtures import metric_backend
from test_bleu import source_log


MATCH = "one two three four"
MISS = "five six seven eight"


def repeated_log(*predictions: str) -> EvalLog:
    log = source_log([(p, MATCH) for p in predictions])
    log.eval.config.epochs = len(predictions)
    assert log.samples
    for epoch, sample in enumerate(log.samples, 1):
        sample.id = 1
        sample.epoch = epoch
    return log


class BleuEpochTests(unittest.TestCase):
    def test_corpus_includes_both_epochs_in_either_order(self):
        with metric_backend("bleu"):
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            for order in ((MATCH, MISS), (MISS, MATCH)):
                result = score(
                    repeated_log(*order), scorer, epochs_reducer=bleu_epochs()
                )
                assert result.results
                # Half of the n-grams match at every order. Lengths agree.
                self.assertAlmostEqual(
                    result.results.scores[0].metrics["BLEU (corpus)"].value, 0.5
                )

    def test_pipeline_options_preserve_the_requested_sentence_mean(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            options = evaluator.score_options(log, {"epochs_reducer": "mean"})
            result = score(log, cast(Scorer, evaluator.scorer), **options)
            assert result.results and result.reductions
            self.assertEqual(result.reductions[0].samples[0].value, 0.5)
            self.assertAlmostEqual(
                result.results.scores[0].metrics["BLEU (corpus)"].value, 0.5
            )

    def test_numeric_reduction_cannot_silently_discard_text(self):
        with metric_backend("bleu"):
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            with self.assertRaisesRegex(ValueError, "bleu_epochs"):
                score(repeated_log(MATCH, MISS), scorer, epochs_reducer="mean")

    def test_reducer_rejects_duplicate_or_invalid_epochs(self):
        with metric_backend("bleu"):
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            for epoch in (1, 0, -1):
                log = repeated_log(MATCH, MISS)
                assert log.samples
                log.samples[1].epoch = epoch
                with (
                    self.subTest(epoch=epoch),
                    self.assertRaisesRegex(ValueError, "epoch"),
                ):
                    score(log, scorer, epochs_reducer=bleu_epochs())

    def test_string_and_integer_ids_cannot_share_a_reduction(self):
        with metric_backend("bleu"):
            log = repeated_log(MATCH, MISS)
            assert log.samples
            log.samples[1].id = "1"
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            with self.assertRaisesRegex(ValueError, "sample ID"):
                score(log, scorer, epochs_reducer=bleu_epochs())
