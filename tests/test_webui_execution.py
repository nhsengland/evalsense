"""The Web UI must report the outcome of scoring, even without an exception."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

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

    def test_standard_and_meta_runs_report_only_their_own_scores(self):
        from inspect_ai import score
        from evalsense.webui.components.execution import run_evaluation
        from evalsense.webui.state import get_initial_state

        storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch("evalsense.workflow.project.PROJECTS_PATH", storage / "projects")
        )
        fixture = RerunFixture(storage, [])
        state = get_initial_state()
        state["model_configs"] = [
            {"model_name": "mockllm/model", "model_args": {}, "generation_args": {}}
        ]
        state["system_prompt"] = "Answer the question. {perturbation_tier_subprompt}"
        state["user_prompt"] = "{prompt}"
        state["perturbation_tiers"] = 2
        state["perturbation_tier_subprompts"] = ["Short", "Long"]
        self.enterContext(
            patch(
                "evalsense.webui.execution.get_dataset_manager",
                return_value=fixture.experiment.dataset_manager,
            )
        )
        self.enterContext(
            patch(
                "evalsense.webui.execution.get_evaluators",
                return_value=[fixture.experiment.evaluator],
            )
        )
        message = run_evaluation(state)
        self.assertIn("completed successfully", message)
        self.assertIn("Evaluations: 1 succeeded", message)
        cached = run_evaluation(state)
        self.assertIn("completed successfully", cached)
        self.assertIn("Evaluations: 0 succeeded, 1 reused", cached)

        state["is_meta_eval"] = True
        with patch(
            "evalsense.workflow.pipeline.score",
            wraps=score,
            side_effect=[ValueError("one tier failed"), DEFAULT],
        ) as scoring:
            partial = run_evaluation(state)
        self.assertEqual(scoring.call_count, 2)
        self.assertIn("partially completed", partial)
        self.assertIn("Evaluations: 1 succeeded, 0 reused, 1 failed", partial)
        self.assertNotIn("successfully", partial)
        retry = run_evaluation(state)
        self.assertIn("completed successfully", retry)
        self.assertIn("Evaluations: 1 succeeded, 1 reused", retry)

    def test_empty_cancelled_and_skipped_evaluations_do_not_claim_success(self):
        from evalsense.webui.components.execution import run_evaluation
        from evalsense.webui.state import get_initial_state
        from evalsense.workflow import ExecutionSummary, StageSummary

        for scores, expected in [
            (StageSummary(), "No evaluations"),
            (StageSummary(cancelled=1), "Evaluation cancelled"),
            (StageSummary(skipped=2), "2 skipped"),
            (StageSummary(succeeded=1, skipped=1), "partially completed"),
        ]:
            with (
                self.subTest(scores=scores),
                patch(
                    "evalsense.webui.components.execution.execute_evaluation",
                    return_value=ExecutionSummary(StageSummary(succeeded=1), scores),
                ),
            ):
                message = run_evaluation(get_initial_state())
                self.assertNotIn("successfully", message)
                self.assertIn(expected, message)

    def test_raised_execution_error_still_warns_and_reports_failure(self):
        from evalsense.webui.components.execution import run_evaluation
        from evalsense.webui.state import get_initial_state

        with (
            patch("gradio.Warning") as warning,
            patch("traceback.print_exc"),
            patch(
                "evalsense.webui.components.execution.execute_evaluation",
                side_effect=ValueError("Invalid configuration"),
            ),
        ):
            message = run_evaluation(get_initial_state())
        warning.assert_called_once()
        self.assertIn("Evaluation failed", message)
        self.assertIn("Invalid configuration", message)
