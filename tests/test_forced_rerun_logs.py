"""A forced replacement must leave a usable on-disk result before publication."""

from pathlib import Path
from unittest.mock import patch

from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log

from evalsense.evaluation import RecordStatus, ResultRecord
from evalsense.workflow import Pipeline, Project
from project_log_fixture import ProjectLogFixture


class ForcedRerunLogTests(ProjectLogFixture):
    def setUp(self):
        super().setUp()
        self.key = self.experiment.generation_record
        self.path = self.write_log(self.project.generation_log_path / "original.json")
        self.original = ResultRecord(status="success", log_location=str(self.path))
        self.project.update_record(self.key, self.original)
        self.contents = self.path.read_bytes()
        self.metadata = self.project.project_path / Project.METADATA_FILE
        self.snapshot = self.metadata.read_bytes()

    def rerun(self):
        return Pipeline(self.experiment, self.project)._generate_on_dataset(
            self.experiment,
            MemoryDataset([Sample(input="sample")]),
            force_rerun=True,
            eval_kwargs=None,
            eval_retry_kwargs=None,
        )

    def assert_preserved(self):
        reopened = Project(self.project.name)
        self.assertEqual(reopened.get_record(self.key), self.original)
        self.assertEqual(self.path.read_bytes(), self.contents)
        self.assertEqual(self.metadata.read_bytes(), self.snapshot)

    def test_interrupt_propagates_and_keeps_the_attempt_for_inspection(self):
        interrupted = KeyboardInterrupt("stop")
        attempts = []

        def interrupt(*, tasks, log_dir, **kwargs):
            attempts.append(
                self.write_log(
                    Path(log_dir) / "partial.json",
                    status="cancelled",
                    task=tasks.name,
                    metadata=tasks.metadata,
                )
            )
            raise interrupted

        with (
            patch("evalsense.workflow.pipeline.eval", side_effect=interrupt),
            self.assertRaises(KeyboardInterrupt) as raised,
        ):
            self.rerun()
        self.assertIs(raised.exception, interrupted)
        self.assert_preserved()
        self.assertEqual(self.project.get_untracked_log_paths("generation"), attempts)

    def test_non_success_and_ambiguous_responses_do_not_replace_the_record(self):
        cases: dict[str, RecordStatus] = {
            "error": "error",
            "cancelled": "cancelled",
            "started": "started",
            "multiple": "success",
            "foreign": "success",
        }
        for outcome in cases:
            with self.subTest(outcome=outcome):
                returned = []

                def generate(*, tasks, log_dir, **kwargs):
                    path = self.write_log(
                        Path(log_dir) / "attempt.json",
                        status=cases[outcome],
                        task=tasks.name,
                        metadata=tasks.metadata if outcome != "foreign" else None,
                    )
                    returned.append(read_eval_log(str(path)))
                    return returned * (2 if outcome == "multiple" else 1)

                with patch("evalsense.workflow.pipeline.eval", side_effect=generate):
                    self.assertFalse(self.rerun())
                self.assertEqual(len(returned), 1)
                self.assert_preserved()

    def test_returned_success_must_match_a_readable_completed_file(self):
        for defect in ("unreadable", "incomplete", "different_run", "missing"):
            with self.subTest(defect=defect):
                returned = []

                def generate(*, tasks, log_dir, **kwargs):
                    path = self.write_log(
                        Path(log_dir) / "attempt.json",
                        task=tasks.name,
                        metadata=tasks.metadata,
                    )
                    log = read_eval_log(str(path))
                    if defect == "unreadable":
                        path.write_text("partial")
                    elif defect == "missing":
                        path.unlink()
                    elif defect == "incomplete":
                        self.write_log(
                            path,
                            status="started",
                            task=tasks.name,
                            metadata=tasks.metadata,
                        )
                    else:
                        log.eval.run_id = "different-run"
                    returned.append(log)
                    return returned

                with patch("evalsense.workflow.pipeline.eval", side_effect=generate):
                    self.assertFalse(self.rerun())
                self.assertEqual(len(returned), 1)
                self.assert_preserved()
