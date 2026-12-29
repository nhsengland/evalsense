"""Per-invocation outcomes from real generation and scoring with local fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evalsense.workflow import ExecutionSummary, StageSummary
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
