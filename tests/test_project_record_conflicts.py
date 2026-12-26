"""A stale operation must not overwrite a newer registration."""

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project, ProjectConflictError
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectRecordConflictTests(ProjectConcurrencyFixture):
    def test_same_key_stale_update_preserves_newer_record(self):
        winner = ResultRecord(status="success")
        self.first.update_record(self.first_key, winner)
        before = self.metadata.read_bytes()
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord(status="error"))
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(Project("concurrent").get_record(self.first_key), winner)

    def test_identical_started_values_still_conflict(self):
        self.first.update_record(self.first_key, ResultRecord())
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord())

    def test_deleted_key_keeps_a_revision_tombstone(self):
        self.first.update_record(self.first_key, ResultRecord())
        self.first.remove_record(self.first_key)
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord())
        self.assertEqual(Project("concurrent").records.generation, {})

    def test_unrelated_read_does_not_acknowledge_changed_key(self):
        self.first.update_record(self.first_key, ResultRecord())
        self.assertIsNone(self.second.get_record(self.second_key))
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord())

    def test_unrelated_update_does_not_acknowledge_changed_key(self):
        self.first.update_record(self.first_key, ResultRecord())
        self.second.update_record(self.second_key, ResultRecord())
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord())

    def test_explicit_read_allows_deliberate_update(self):
        self.first.update_record(self.first_key, ResultRecord())
        self.second.get_record(self.first_key)
        self.second.update_record(self.first_key, ResultRecord(status="success"))
        saved = Project("concurrent").get_record(self.first_key)
        assert saved is not None
        self.assertEqual(saved.status, "success")

    def test_frozen_revision_rejects_update_after_another_read(self):
        revision = self.first.update_record(self.first_key, ResultRecord())
        self.second.get_record(self.first_key)
        self.second.update_record(self.first_key, ResultRecord(status="success"))
        self.first.get_record(self.first_key)
        with self.assertRaises(ProjectConflictError):
            self.first.update_record(
                self.first_key, ResultRecord(status="error"), expected_revision=revision
            )

    def test_stale_removal_preserves_newer_record(self):
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        with self.assertRaises(ProjectConflictError):
            self.second.remove_record(self.first_key)
        self.assertIn(self.first_key, Project("concurrent").records.generation)
