"""Log ownership is checked against the metadata held by the transaction."""

from pathlib import Path
from unittest.mock import patch

from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSpec, write_eval_log

from evalsense.evaluation import GenerationSource, ResultRecord
from evalsense.workflow import Project
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectTransactionLogTests(ProjectConcurrencyFixture):
    def write_log(self, name="2026_input.json"):
        path = self.first.generation_log_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_eval_log(
            EvalLog(
                status="success",
                eval=EvalSpec(
                    created="2026-01-01T00:00:00Z", task="fixture", model="mockllm/model",
                    dataset=EvalDataset(), config=EvalConfig(),
                ), samples=[],
            ), location=str(path),
        )
        return path

    def test_peer_reference_prevents_superseded_log_deletion(self):
        path = self.write_log()
        result = ResultRecord(status="success", log_location=str(path))
        self.first.update_record(self.first_key, result)
        self.second.update_record(self.second_key, result)

        self.first.update_record(self.first_key, ResultRecord(), keep_previous_log=False)

        self.assertTrue(path.is_file())
        self.assertEqual(Project("concurrent").get_record(self.second_key), result)

    def test_peer_source_reference_prevents_generation_log_deletion(self):
        path = self.write_log()
        self.first.update_record(
            self.first_key, ResultRecord(status="success", log_location=str(path))
        )
        evaluation = self.first_key.get_evaluation_record("exact")
        self.second.update_record(
            evaluation, ResultRecord(source_generation=GenerationSource.capture(path))
        )

        self.first.remove_record(self.first_key)

        self.assertTrue(path.is_file())
        self.assertIn(evaluation, Project("concurrent").records.evaluation)

    def test_explicit_cleanup_reloads_peer_registrations(self):
        path = self.write_log()
        before = path.read_bytes()
        self.second.update_record(
            self.second_key, ResultRecord(status="success", log_location=str(path))
        )

        self.first.cleanup_incomplete_logs()

        self.assertEqual(path.read_bytes(), before)
        self.assertIn(self.second_key, self.first.records.generation)

    def test_cleanup_rechecks_references_added_while_reading(self):
        path = self.write_log()
        before = path.read_bytes()
        from evalsense.workflow import project as project_module
        read = project_module.read_eval_log

        def register(location):
            result = read(location)
            self.first.update_record(
                self.first_key, ResultRecord(status="success", log_location=str(path))
            )
            return result

        with patch("evalsense.workflow.project.read_eval_log", side_effect=register):
            self.first.cleanup_incomplete_logs()

        self.assertEqual(path.read_bytes(), before)
        self.assertIn(self.first_key, Project("concurrent").records.generation)

    def test_missing_log_pruning_preserves_peer_records(self):
        path = self.write_log()
        self.first.update_record(
            self.first_key, ResultRecord(status="success", log_location=str(path))
        )
        self.second.update_record(self.second_key, ResultRecord(status="success"))
        path.unlink()

        self.assertIsNone(self.first.get_record(self.first_key))

        self.assertEqual(
            Project("concurrent").records.generation,
            {self.second_key: ResultRecord(status="success")},
        )

    def test_failed_evaluation_refresh_preserves_existing_score_file(self):
        path = self.write_log()
        self.first.update_record(
            self.first_key, ResultRecord(status="success", log_location=str(path))
        )
        key = self.first_key.get_evaluation_record("exact")
        initial = self.first.get_record(key, init_eval_record_from_generations=True)
        assert initial is not None and initial.log_location is not None
        legacy = initial.model_copy(update={"source_generation": None, "status": "success"})
        self.first.update_record(key, legacy)
        score_path = Path(initial.log_location)
        score_path.write_bytes(score_path.read_bytes() + b"\n")
        before_log = score_path.read_bytes()
        before_metadata = self.metadata.read_bytes()

        with patch.object(self.first, "_save", side_effect=OSError("publication failed")):
            with self.assertRaisesRegex(OSError, "publication failed"):
                self.first.get_record(key, init_eval_record_from_generations=True)

        self.assertEqual(score_path.read_bytes(), before_log)
        self.assertEqual(self.metadata.read_bytes(), before_metadata)
        self.assertEqual(self.first.records.evaluation[key], legacy)
