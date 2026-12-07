"""Metadata failures preserve committed records and the logs they reference."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project
from evalsense.workflow.project import ProjectRecords
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectTransactionFailureTests(ProjectConcurrencyFixture):
    def setUp(self):
        super().setUp()
        self.old_path = self.first.generation_log_path / "old-attempt" / "result.json"
        self.new_path = self.first.generation_log_path / "new-attempt" / "result.json"
        for path, content in (
            (self.old_path, b"previous complete log"),
            (self.new_path, b"replacement complete log"),
        ):
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        self.previous = ResultRecord(
            status="success", log_location=str(self.old_path)
        )
        self.replacement = ResultRecord(
            status="success", log_location=str(self.new_path)
        )
        self.first.update_record(self.first_key, self.previous)

    def assert_preserved(self, metadata, records):
        self.assertEqual(self.metadata.read_bytes(), metadata)
        self.assertEqual(self.first.records, records)
        self.assertEqual(self.old_path.read_bytes(), b"previous complete log")
        self.assertEqual(self.new_path.read_bytes(), b"replacement complete log")
        self.assertEqual(list(self.first.project_path.glob(".metadata-*.tmp")), [])

    def assert_retry_commits_once(self, before_revision):
        revision = self.first.update_record(self.first_key, self.replacement)
        self.assertEqual(revision, before_revision + 1)
        saved = ProjectRecords.model_validate_json(self.metadata.read_text())
        self.assertEqual(saved.revision, revision)
        self.assertEqual(saved.generation[self.first_key], self.replacement)
        self.assertFalse(self.old_path.exists())
        self.assertEqual(self.new_path.read_bytes(), b"replacement complete log")

    def test_serialization_failure_preserves_logs_state_and_revision(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)
        with patch.object(
            ProjectRecords, "model_dump_json", side_effect=ValueError("serialize failed")
        ):
            with self.assertRaisesRegex(ValueError, "serialize failed"):
                self.first.update_record(self.first_key, self.replacement)
        self.assert_preserved(metadata, records)
        self.assert_retry_commits_once(records.revision)

    def test_temporary_file_creation_failure_preserves_committed_state(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)
        with patch(
            "evalsense.workflow.project.NamedTemporaryFile",
            side_effect=OSError("temporary file unavailable"),
        ):
            with self.assertRaisesRegex(OSError, "temporary file unavailable"):
                self.first.update_record(self.first_key, self.replacement)
        self.assert_preserved(metadata, records)
        self.assert_retry_commits_once(records.revision)

    def test_partial_temporary_write_does_not_replace_metadata_or_delete_logs(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)

        @contextmanager
        def interrupted_write(*args, **kwargs):
            with NamedTemporaryFile(*args, **kwargs) as stream:
                original_write = stream.write

                def write_prefix(payload):
                    original_write(payload[:20])
                    stream.flush()
                    raise OSError("partial metadata write")

                with patch.object(stream, "write", side_effect=write_prefix):
                    yield stream

        with patch(
            "evalsense.workflow.project.NamedTemporaryFile",
            side_effect=interrupted_write,
        ):
            with self.assertRaisesRegex(OSError, "partial metadata write"):
                self.first.update_record(self.first_key, self.replacement)
        self.assert_preserved(metadata, records)
        self.assert_retry_commits_once(records.revision)

    def test_flush_failure_rolls_back_replacement_and_allows_retry(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)
        with patch(
            "evalsense.workflow.project.os.fsync", side_effect=OSError("flush failed")
        ):
            with self.assertRaisesRegex(OSError, "flush failed"):
                self.first.update_record(self.first_key, self.replacement)
        self.assert_preserved(metadata, records)
        self.assert_retry_commits_once(records.revision)

    def test_replace_failure_rolls_back_replacement_and_allows_retry(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self.first.update_record(self.first_key, self.replacement)
        self.assert_preserved(metadata, records)
        self.assert_retry_commits_once(records.revision)

    def test_failed_record_removal_preserves_the_registered_log(self):
        metadata = self.metadata.read_bytes()
        records = self.first.records.model_copy(deep=True)
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self.first.remove_record(self.first_key)
        self.assert_preserved(metadata, records)
        self.first.remove_record(self.first_key)
        self.assertNotIn(self.first_key, self.first.records.generation)
        self.assertEqual(self.first.records.revision, records.revision + 1)
        self.assertFalse(self.old_path.exists())

    def test_post_commit_deletion_failure_keeps_the_new_registration(self):
        before_revision = self.first.records.revision
        unlink = Path.unlink

        def fail_old_log(path, *args, **kwargs):
            if path == self.old_path:
                raise PermissionError("old log is read-only")
            return unlink(path, *args, **kwargs)

        with (
            patch.object(Path, "unlink", autospec=True, side_effect=fail_old_log),
            patch("evalsense.workflow.project.logger.warning") as warning,
        ):
            revision = self.first.update_record(self.first_key, self.replacement)
        warning.assert_called_once()
        self.assertEqual(revision, before_revision + 1)
        self.assertEqual(self.first.records.generation[self.first_key], self.replacement)
        saved = ProjectRecords.model_validate_json(self.metadata.read_text())
        self.assertEqual(saved.generation[self.first_key], self.replacement)
        self.assertEqual(saved.revision, revision)
        self.assertEqual(self.old_path.read_bytes(), b"previous complete log")
        self.assertEqual(self.new_path.read_bytes(), b"replacement complete log")

    def test_corrupt_metadata_is_not_replaced_with_an_instances_snapshot(self):
        records = self.first.records.model_copy(deep=True)
        for corrupt in (b"", b'{"generation": ['):
            with self.subTest(corrupt=corrupt):
                self.metadata.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    self.first.update_record(self.first_key, self.replacement)
                self.assertEqual(self.metadata.read_bytes(), corrupt)
                self.assertEqual(self.first.records, records)
                self.assertEqual(self.old_path.read_bytes(), b"previous complete log")
                self.assertEqual(
                    self.new_path.read_bytes(), b"replacement complete log"
                )
                self.assertEqual(
                    list(self.first.project_path.glob(".metadata-*.tmp")), []
                )

    def test_missing_log_pruning_failure_does_not_commit_partial_metadata(self):
        self.old_path.unlink()
        metadata = self.metadata.read_bytes()
        before = json.loads(metadata)
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self.first.get_record(self.first_key)
        self.assertEqual(self.metadata.read_bytes(), metadata)
        self.assertEqual(self.first.records.revision, before["revision"])
        self.assertIn(self.first_key, self.first.records.generation)
        self.assertIsNone(self.first.get_record(self.first_key))
        reopened = Project("concurrent")
        self.assertNotIn(self.first_key, reopened.records.generation)
        self.assertEqual(reopened.records.revision, before["revision"] + 1)

    def test_post_commit_path_error_keeps_the_new_registration(self):
        before_revision = self.first.records.revision
        with (
            patch.object(
                self.first, "_is_referenced_log_path",
                side_effect=RuntimeError("Symlink loop while resolving a reference"),
            ),
            patch("evalsense.workflow.project.logger.warning") as warning,
        ):
            revision = self.first.update_record(self.first_key, self.replacement)
        warning.assert_called_once()
        self.assertEqual(revision, before_revision + 1)
        saved = ProjectRecords.model_validate_json(self.metadata.read_text())
        self.assertEqual(saved.generation[self.first_key], self.replacement)
        self.assertEqual(self.first.records, saved)
        self.assertEqual(self.old_path.read_bytes(), b"previous complete log")
