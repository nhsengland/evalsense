"""Verify corpus BLEU across generation copies, persisted results and reruns."""

from contextlib import contextmanager
import math
from pathlib import Path
import tempfile
from typing import Iterator

import unittest
from unittest.mock import patch

from inspect_ai.log import EvalLog, write_eval_log

from evalsense.evaluation import ExperimentConfig, ResultRecord
from evalsense.evaluation.evaluators import get_bleu_evaluator
from evalsense.workflow import Pipeline, Project
from evalsense.workflow.analysers import TabularResultAnalyser
from metric_fixtures import metric_backend
from test_bleu_epochs import MATCH, MISS, repeated_log
from test_metric_implementation import experiment


@contextmanager
def saved_run(
    log: EvalLog, suffix: str = "json"
) -> Iterator[tuple[ExperimentConfig, Project]]:
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp)),
        metric_backend("bleu"),
    ):
        exp = experiment(get_bleu_evaluator())
        project = Project("epochs")
        project.generation_log_path.mkdir(parents=True)
        path = project.generation_log_path / f"2026_task_epochs.{suffix}"
        write_eval_log(log, location=str(path))
        project.update_record(
            exp.generation_record,
            ResultRecord(status="success", log_location=str(path)),
        )
        original = path.read_bytes()
        yield exp, project
        if path.read_bytes() != original:
            raise AssertionError("Scoring changed the original generation log")


class BleuPipelineTests(unittest.TestCase):
    def test_reopened_project_retains_corpus_and_sentence_scores(self):
        for suffix in ("json", "eval"):
            with (
                self.subTest(suffix=suffix),
                saved_run(repeated_log(MATCH, "one two"), suffix) as (exp, project),
            ):
                Pipeline(exp, project).evaluate(show_progress=False)
                reopened = Project("epochs")
                record = reopened.get_record(exp.evaluation_record)
                assert record
                self.assertEqual(record.status, "success", record.error_message)
                saved = reopened.get_log(exp.evaluation_record)
                assert saved and saved.results and saved.samples and saved.reductions
                self.assertEqual(saved.eval.config.epochs_reducer, ["bleu_epochs"])
                self.assertEqual(saved.reductions[0].samples[0].value, 0.5)
                self.assertEqual([s.epoch for s in saved.samples], [1, 2])
                for sample, value in zip(saved.samples, (1.0, 0.0), strict=True):
                    assert sample.scores
                    self.assertEqual(sample.scores["Sentence BLEU"].value, value)
                metric = saved.results.scores[0].metrics["BLEU (corpus)"]
                self.assertEqual(metric.params, {"aggregation": "pooled_epochs"})
                expected = math.exp(1 - 8 / 6)
                self.assertAlmostEqual(metric.value, expected)
                summary = TabularResultAnalyser()(reopened)
                self.assertAlmostEqual(
                    summary["Sentence BLEU/BLEU (corpus)"][0], expected
                )

    def test_reuse_and_forced_rescoring(self):
        with saved_run(repeated_log(MISS, MATCH)) as (exp, project):
            Pipeline(exp, project).evaluate(show_progress=False)
            reopened = Project("epochs")
            pipeline = Pipeline(exp, reopened)
            with patch("evalsense.workflow.pipeline.score") as score:
                pipeline.evaluate(show_progress=False)
                score.assert_not_called()
            pipeline.evaluate(show_progress=False, force_rerun=True)
            record = reopened.get_record(exp.evaluation_record)
            assert record
            self.assertEqual(record.status, "success", record.error_message)
            saved = reopened.get_log(exp.evaluation_record)
            assert saved and saved.results
            self.assertEqual(len(saved.results.scores), 1)
            self.assertAlmostEqual(
                saved.results.scores[0].metrics["BLEU (corpus)"].value, 0.5
            )

    def test_incompatible_reducer_is_recorded_as_a_failure(self):
        log = repeated_log(MISS, MATCH)
        log.eval.config.epochs_reducer = ["max"]
        with saved_run(log) as (exp, project):
            Pipeline(exp, project).evaluate(show_progress=False)
            result = Project("epochs").get_record(exp.evaluation_record)
            assert result
            self.assertEqual(result.status, "error")
            self.assertIn("reducer", result.error_message or "")

    def test_incomplete_epochs_never_enter_successful_summaries(self):
        log = repeated_log(MATCH)
        log.eval.config.epochs = 2
        with saved_run(log) as (exp, project):
            Pipeline(exp, project).evaluate(show_progress=False)
            reopened = Project("epochs")
            result = reopened.get_record(exp.evaluation_record)
            assert result
            self.assertEqual(result.status, "error")
            self.assertIn("Incomplete", result.error_message or "")
            self.assertEqual(TabularResultAnalyser()(reopened).height, 0)
