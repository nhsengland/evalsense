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
