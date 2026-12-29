"""The Web UI must report the outcome of scoring, even without an exception."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_evaluation_reruns import RerunFixture


@unittest.skipUnless(find_spec("gradio"), "webui extra not installed")
class WebExecutionTests(unittest.TestCase):
    def test_caught_scoring_failure_is_not_a_success(self):
        from evalsense.webui.components.execution import run_evaluation
        from evalsense.webui.state import get_initial_state

        storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch("evalsense.workflow.project.PROJECTS_PATH", storage / "projects")
        )
        fixture = RerunFixture(storage, ["yes"])
        fixture.fail_scoring = True
        with (
            patch("evalsense.webui.execution.get_dataset_manager"),
            patch("evalsense.webui.execution.Pipeline", return_value=fixture.pipeline),
        ):
            message = run_evaluation(get_initial_state())

        fixture.reopen()
        result = fixture.project.get_record(fixture.experiment.evaluation_record)
        assert result is not None
        self.assertEqual(result.status, "error")
        self.assertEqual(fixture.scored, ["yes"])
        self.assertNotIn("successfully", message)
        self.assertIn("Evaluation failed", message)
        self.assertIn("1 failed", message)
