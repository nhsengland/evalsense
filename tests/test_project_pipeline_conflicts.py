"""Long pipeline operations retain the revision they started from."""

from pathlib import Path
from unittest.mock import patch

from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSpec, write_eval_log
from inspect_ai.scorer import exact
from inspect_ai.solver import generate

from evalsense.datasets.managers.huggingface import HuggingFaceDatasetManager
from evalsense.evaluation import Evaluator, ExperimentConfig, ResultRecord
from evalsense.generation import GenerationSteps, ModelConfig
from evalsense.workflow import Pipeline, Project, ProjectConflictError
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectPipelineConflictTests(ProjectConcurrencyFixture):
    def setUp(self):
        super().setUp()
        self.experiment = ExperimentConfig(
            HuggingFaceDatasetManager("fixture", version="1", splits=["test"]),
            GenerationSteps("generate", generate()), ModelConfig("mockllm/model"),
            evaluator=Evaluator("exact", exact()),
        )
        self.generation = self.experiment.generation_record
        self.evaluation = self.experiment.evaluation_record
        self.pipeline = Pipeline(self.experiment, self.first)

    def generate(self):
        self.pipeline._generate_on_dataset(
            self.experiment, MemoryDataset([Sample(input="test")]),
            force_rerun=False, eval_kwargs=None, eval_retry_kwargs=None,
        )

    def write_generation(self, project, name):
        path = project.generation_log_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_eval_log(
            EvalLog(
                status="success",
                eval=EvalSpec(
                    created="2026-01-01T00:00:00Z", task="test", model="mockllm/model",
                    dataset=EvalDataset(), config=EvalConfig(),
                    metadata={"marker": name},
                ), samples=[],
            ), location=str(path),
        )
        project.get_record(self.generation)
        project.update_record(
            self.generation, ResultRecord(status="success", log_location=str(path)),
            keep_previous_log=True,
        )
        return path

    def test_generation_completion_does_not_replace_peer_success(self):
        winner = ResultRecord(status="success", error_message="peer")

        def complete_peer(**kwargs):
            self.second.get_record(self.generation)
            self.second.update_record(self.generation, winner)
            return []

        with patch("evalsense.workflow.pipeline.eval", side_effect=complete_peer):
            with self.assertRaises(ProjectConflictError):
                self.generate()
        self.assertEqual(Project("concurrent").get_record(self.generation), winner)

    def test_generation_error_does_not_replace_peer_success(self):
        winner = ResultRecord(status="success", error_message="peer")

        def fail_after_peer(**kwargs):
            self.second.get_record(self.generation)
            self.second.update_record(self.generation, winner)
            raise RuntimeError("model failed")

        with patch("evalsense.workflow.pipeline.eval", side_effect=fail_after_peer):
            with self.assertRaises(ProjectConflictError):
                self.generate()
        self.assertEqual(Project("concurrent").get_record(self.generation), winner)

    def test_conflict_before_model_call_does_not_write_an_error(self):
        update = self.first.update_record
        winner = ResultRecord(status="success")

        def race(key, value, **kwargs):
            self.second.update_record(self.generation, winner)
            return update(key, value, **kwargs)

        with (
            patch.object(self.first, "update_record", side_effect=race) as writes,
            patch("evalsense.workflow.pipeline.eval") as model,
        ):
            with self.assertRaises(ProjectConflictError):
                self.generate()
        self.assertEqual(writes.call_count, 1)
        model.assert_not_called()
        self.assertEqual(Project("concurrent").get_record(self.generation), winner)

    def test_new_success_is_rechecked_before_generation(self):
        self.second.update_record(self.generation, ResultRecord(status="success"))
        before = self.metadata.read_bytes()
        with patch("evalsense.workflow.pipeline.eval") as model:
            self.generate()
        model.assert_not_called()
        self.assertEqual(self.metadata.read_bytes(), before)

    def test_source_change_between_precheck_and_commit_cannot_record_success(self):
        self.write_generation(self.first, "2026_first.json")
        update = self.first.update_record
        changed = False

        def race(key, value, **kwargs):
            nonlocal changed
            if key == self.evaluation and value.status == "success" and not changed:
                changed = True
                self.write_generation(self.second, "2026_second.json")
            return update(key, value, **kwargs)

        with (
            patch.object(self.first, "update_record", side_effect=race),
            patch("evalsense.workflow.pipeline.score", side_effect=lambda log, **kw: log),
        ):
            with self.assertRaisesRegex(ProjectConflictError, "Generation source changed"):
                self.pipeline.evaluate(show_progress=False)
        saved = Project("concurrent").get_record(self.evaluation)
        assert saved is not None
        self.assertEqual(saved.status, "started")

    def test_evaluation_commit_and_error_fallback_keep_peer_registration(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                self.first = Project("concurrent", reset_project=True)
                self.second = Project("concurrent")
                self.pipeline = Pipeline(self.experiment, self.first)
                self.write_generation(self.first, "2026_input.json")
                winner = None

                def peer_scores(log, **kwargs):
                    nonlocal winner
                    current = self.second.get_record(self.evaluation)
                    assert current is not None
                    winner = current.model_copy(update={"status": "success"})
                    self.second.update_record(self.evaluation, winner)
                    if fail:
                        raise RuntimeError("scoring failed")
                    return log

                with patch("evalsense.workflow.pipeline.score", side_effect=peer_scores):
                    with self.assertRaises(ProjectConflictError):
                        self.pipeline.evaluate(show_progress=False)
                self.assertEqual(Project("concurrent").get_record(self.evaluation), winner)
                assert winner is not None and winner.log_location is not None
                self.assertTrue(Path(winner.log_location).is_file())
