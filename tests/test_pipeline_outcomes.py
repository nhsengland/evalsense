"""Per-invocation outcomes from real generation and scoring with local fixtures."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evalsense.evaluation import Evaluator
from evalsense.workflow import ExecutionSummary, Pipeline, StageSummary
from test_evaluation_reruns import RerunFixture


class PipelineOutcomeTests(unittest.TestCase):
    def setUp(self):
        storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch("evalsense.workflow.project.PROJECTS_PATH", storage / "projects")
        )
        self.fixture = RerunFixture(storage, ["yes"])
        self.options = {"display": "none", "log_format": "json"}

    def test_scoring_failure_retry_and_reuse_are_separate_outcomes(self):
        pipeline = self.fixture.pipeline
        self.fixture.fail_scoring = True
        first = pipeline.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(
            first, ExecutionSummary(StageSummary(succeeded=1), StageSummary(failed=1))
        )
        self.fixture.fail_scoring = False
        retry = pipeline.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(
            retry, ExecutionSummary(StageSummary(reused=1), StageSummary(succeeded=1))
        )
        self.fixture.reopen()
        cached = self.fixture.pipeline.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(
            cached, ExecutionSummary(StageSummary(reused=1), StageSummary(reused=1))
        )
        self.assertEqual(first.evaluations.failed, 1)
        self.assertEqual(self.fixture.generated, ["yes"])
        self.assertEqual(self.fixture.scored, ["yes", "yes"])

    def test_missing_score_log_records_failure_and_allows_retry(self):
        pipeline = self.fixture.pipeline
        pipeline.generate(show_progress=False, eval_kwargs=self.options)
        generation = self.fixture.generation_path().read_bytes()
        with patch("evalsense.workflow.pipeline.score", return_value=None):
            summary = pipeline.evaluate(show_progress=False)
        self.assertEqual(summary, StageSummary(failed=1))
        self.fixture.reopen()
        result = self.fixture.project.get_record(self.fixture.experiment.evaluation_record)
        assert result is not None
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.log_location)
        self.assertIn("No log returned", result.error_message or "")
        self.assertEqual(self.fixture.generation_path().read_bytes(), generation)
        self.assertEqual(
            self.fixture.pipeline.evaluate(show_progress=False), StageSummary(succeeded=1)
        )
        self.assertEqual(self.fixture.generated, ["yes"])

    def test_one_generation_can_have_both_reused_and_failed_scores(self):
        self.fixture.run("json")
        self.fixture.reopen()
        original = self.fixture.experiment
        assert original.evaluator is not None
        second = replace(
            original, evaluator=Evaluator("second", original.evaluator.scorer, version="1")
        )
        self.fixture.fail_scoring = True
        batch = Pipeline(
            [original, second, original], self.fixture.project, maintain_order=True
        )
        summary = batch.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(summary.generations, StageSummary(reused=1))
        self.assertEqual(summary.evaluations, StageSummary(reused=1, failed=1))
        self.assertEqual(self.fixture.generated, ["yes"])
        self.assertEqual(self.fixture.scored, ["yes", "yes"])

    def test_failed_generation_skips_each_dependent_score(self):
        original = self.fixture.experiment
        assert original.evaluator is not None
        second = replace(
            original, evaluator=Evaluator("second", original.evaluator.scorer, version="1")
        )
        pipeline = Pipeline([original, second], self.fixture.project)
        with patch("evalsense.workflow.pipeline.eval", side_effect=RuntimeError("offline")):
            summary = pipeline.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(summary.generations, StageSummary(failed=1))
        self.assertEqual(summary.evaluations, StageSummary(skipped=2))
        self.assertEqual(self.fixture.scored, [])

    def test_cancelled_score_and_interrupted_scoring_are_distinct(self):
        def cancel(log, **kwargs):
            log.status = "cancelled"
            return log

        pipeline = self.fixture.pipeline
        with patch("evalsense.workflow.pipeline.score", side_effect=cancel):
            summary = pipeline.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(summary.evaluations, StageSummary(cancelled=1))
        with (
            patch("evalsense.workflow.pipeline.score", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            pipeline.evaluate(show_progress=False)

    def test_only_requested_evaluations_are_counted(self):
        original = self.fixture.experiment
        generation_only = replace(original, evaluator=None)
        run = Pipeline(generation_only, self.fixture.project).run(
            show_progress=False, eval_kwargs=self.options
        )
        self.assertEqual(run.generations, StageSummary(succeeded=1))
        self.assertEqual(run.evaluations, StageSummary())
        mixed = Pipeline([original, generation_only], self.fixture.project)
        summary = mixed.run(show_progress=False, eval_kwargs=self.options)
        self.assertEqual(summary.generations, StageSummary(reused=1))
        self.assertEqual(summary.evaluations, StageSummary(succeeded=1))
        self.assertEqual(self.fixture.scored, ["yes"])
