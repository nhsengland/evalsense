"""Exercise corpus aggregation through Inspect with the pinned BLEU backend."""

from dataclasses import replace
from itertools import permutations
import math
import unittest
from typing import cast

from inspect_ai import score
from inspect_ai.log import EvalError, EvalLog
from inspect_ai.scorer import SampleScore, Score, Scorer, max_score, mean, mean_score

from evalsense.evaluation.evaluators import bleu_epochs, bleu_metric, get_bleu_evaluator
from evalsense.evaluation.metric_implementation import MetricImplementation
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

    def test_declared_epochs_must_all_be_present(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            log.eval.config.epochs = 3
            with self.assertRaisesRegex(ValueError, "expected 3 epochs"):
                evaluator.score_options(log, {})

    def test_missing_epoch_count_is_inferred_across_samples(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            log.eval.config.epochs = None
            self.assertIn("epochs_reducer", evaluator.score_options(log, {}))
            assert log.samples
            log.samples.append(log.samples[0].model_copy(update={"id": 2}))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                evaluator.score_options(log, {})

    def test_duplicate_epoch_cannot_replace_missing_generation(self):
        with metric_backend("bleu"):
            log = repeated_log(MATCH, MISS)
            assert log.samples
            log.samples[1].epoch = 1
            with self.assertRaisesRegex(ValueError, "duplicate"):
                get_bleu_evaluator().score_options(log, {})

    def test_failed_or_empty_generation_logs_are_rejected(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            assert log.samples
            log.samples[1].error = EvalError(
                message="failed", traceback="", traceback_ansi=""
            )
            with self.assertRaisesRegex(ValueError, "Failed BLEU generation"):
                evaluator.score_options(log, {})
            log.samples = []
            with self.assertRaisesRegex(ValueError, "non-empty"):
                evaluator.score_options(log, {})


class BleuReducerTests(unittest.TestCase):
    def test_explicit_reducer_takes_precedence_without_mutating_callers(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            log.eval.config.epochs_reducer = ["max"]
            for reducer in (
                "mean",
                ["mean"],
                mean_score(),
                [bleu_epochs()],
                "bleu_epochs",
            ):
                options = {"epochs_reducer": reducer, "action": "overwrite"}
                resolved = evaluator.score_options(log, options)
                self.assertIs(options["epochs_reducer"], reducer)
                self.assertEqual(resolved["action"], "overwrite")
                result = score(log, cast(Scorer, evaluator.scorer), **resolved)
                assert result.results
                self.assertEqual(result.results.scores[0].reducer, "bleu_epochs")
                self.assertEqual(log.eval.config.epochs_reducer, ["max"])

    def test_rejects_incompatible_or_multiple_reducers(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            log = repeated_log(MATCH, MISS)
            for reducer in (
                "median",
                ["mean", "max"],
                [],
                max_score(),
                lambda scores: scores[0],
            ):
                with (
                    self.subTest(reducer=reducer),
                    self.assertRaisesRegex(ValueError, "reducer"),
                ):
                    evaluator.score_options(log, {"epochs_reducer": reducer})
            log.eval.config.epochs_reducer = ["max"]
            with self.assertRaisesRegex(ValueError, "reducer"):
                evaluator.score_options(log, {})

    def test_custom_sentence_metrics_keep_their_reducer(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator(metrics=[mean()])
            log = repeated_log(MATCH, MISS)
            options = evaluator.score_options(log, {"epochs_reducer": "max"})
            result = score(log, cast(Scorer, evaluator.scorer), **options)
            assert result.results
            self.assertEqual(result.results.scores[0].metrics["mean"].value, 1.0)
            self.assertEqual(result.results.scores[0].reducer, "max")

    def test_single_epoch_keeps_original_options(self):
        with metric_backend("bleu"):
            options = {"epochs_reducer": "max"}
            self.assertEqual(
                get_bleu_evaluator().score_options(repeated_log(MATCH), options),
                options,
            )


class BleuProvenanceTests(unittest.TestCase):
    def test_corpus_policy_survives_custom_metric_names(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator(name="study", scorer_name="sentence")
            for log in (repeated_log(MATCH), repeated_log(MATCH, MISS)):
                result = score(
                    log,
                    cast(Scorer, evaluator.scorer),
                    **evaluator.score_options(log, {}),
                )
                assert result.results
                aggregate = result.results.scores[0]
                self.assertEqual(aggregate.name, "sentence")
                self.assertEqual(
                    aggregate.metrics["study (corpus)"].params,
                    {"aggregation": "pooled_epochs"},
                )

    def test_legacy_evaluation_has_a_distinct_cache_key(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator()
            old = replace(
                evaluator,
                cache_parameters={
                    "method": "bleu",
                    "scorer_name": "Sentence BLEU",
                    "metrics": None,
                },
            )
            self.assertNotEqual(old.cache_key, evaluator.cache_key)
            self.assertEqual(get_bleu_evaluator().cache_key, evaluator.cache_key)

    def test_custom_metrics_do_not_claim_corpus_aggregation(self):
        with metric_backend("bleu"):
            evaluator = get_bleu_evaluator(metrics=[mean()])
            assert evaluator.cache_parameters
            self.assertNotIn("corpus_aggregation", evaluator.cache_parameters)


class PooledBleuTests(unittest.TestCase):
    def corpus(self, log: EvalLog) -> float:
        evaluator = get_bleu_evaluator()
        result = score(
            log, cast(Scorer, evaluator.scorer), **evaluator.score_options(log, {})
        )
        assert result.results
        return result.results.scores[0].metrics["BLEU (corpus)"].value

    def test_pool_counts_before_taking_geometric_mean(self):
        with metric_backend("bleu"):
            # Three predictions, one reference repeated. Precisions are
            # 6/12, 4/9, 2/6 and 1/3. Only one sentence has nonzero BLEU.
            expected = (6 / 12 * 4 / 9 * 2 / 6 * 1 / 3) ** 0.25
            for order in permutations((MATCH, MISS, "one two x y")):
                with self.subTest(order=order):
                    self.assertAlmostEqual(
                        self.corpus(repeated_log(*order)), expected, places=12
                    )

    def test_brevity_penalty_is_applied_once_after_pooling(self):
        # A two-token prefix has zero sentence BLEU. Every observed n-gram
        # matches in the pooled corpus, with 6 predicted and 8 reference tokens.
        with metric_backend("bleu"):
            for order in ((MATCH, "one two"), ("one two", MATCH)):
                self.assertAlmostEqual(
                    self.corpus(repeated_log(*order)), math.exp(1 - 8 / 6), places=12
                )

    def test_interleaved_samples_keep_identical_repetitions(self):
        log = repeated_log(MATCH, MISS)
        other = repeated_log(MISS, MISS)
        assert log.samples and other.samples
        for sample in other.samples:
            sample.id = "second"
            sample.target = MISS
        a, b = log.samples
        c, d = other.samples
        with metric_backend("bleu"):
            for sequence in ([a, c, b, d], [d, b, c, a], [a, b, c, d]):
                log.samples = sequence
                self.assertAlmostEqual(self.corpus(log), 0.75, places=12)

    def test_equal_predictions_count_once_per_epoch(self):
        with metric_backend("bleu"):
            self.assertAlmostEqual(self.corpus(repeated_log(MATCH, MATCH, MISS)), 2 / 3)
            self.assertAlmostEqual(self.corpus(repeated_log(MATCH, MISS, MISS)), 1 / 3)


class BleuMetadataTests(unittest.TestCase):
    def test_malformed_or_empty_reductions_fail_before_compute(self):
        metric = bleu_metric()
        with self.assertRaisesRegex(ValueError, "at least one"):
            metric([])
        for invalid in ([], None, {}, "one two three four", [None]):
            sample = SampleScore(
                score=Score(value=1, metadata={"bleu_observations": invalid})
            )
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                metric([sample])

    def test_invalid_later_observation_is_not_hidden_by_the_first(self):
        valid = {
            "metric_provenance": MetricImplementation.resolve("bleu").provenance,
            "prediction": MATCH,
            "reference": MATCH,
        }
        for key, value, error in (
            ("metric_provenance", {}, "same recorded"),
            ("prediction", None, "prediction"),
            ("prediction", " ", "prediction"),
            ("reference", [], "reference"),
            ("reference", "", "reference"),
        ):
            bad = {**valid, key: value}
            sample = SampleScore(
                score=Score(value=0.5, metadata={"bleu_observations": [valid, bad]})
            )
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, error),
            ):
                bleu_metric()([sample])

    def test_lossy_reducers_are_detected_even_for_identical_predictions(self):
        with metric_backend("bleu"):
            scorer = cast(Scorer, get_bleu_evaluator().scorer)
            for reducer in (None, "mean", "median", "max"):
                with (
                    self.subTest(reducer=reducer),
                    self.assertRaisesRegex(ValueError, "bleu_epochs"),
                ):
                    score(repeated_log(MATCH, MATCH), scorer, epochs_reducer=reducer)
