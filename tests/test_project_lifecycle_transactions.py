"""A project instance cannot mutate a replacement with the same name."""

import os

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project, ProjectConflictError
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectLifecycleTransactionTests(ProjectConcurrencyFixture):
    def test_reset_rejects_updates_from_both_old_instances(self):
        old_id = self.first.records.project_id
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        replacement = Project("concurrent", reset_project=True)
        replacement.update_record(self.second_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()

        self.assertNotEqual(replacement.records.project_id, old_id)
        for stale in (self.first, self.second):
            with self.subTest(stale=stale):
                with self.assertRaises(ProjectConflictError):
                    stale.update_record(self.first_key, ResultRecord())
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.second_key: ResultRecord(status="success")},
        )

    def test_remove_and_recreate_rejects_old_writer(self):
        old_id = self.first.records.project_id
        self.first.remove()
        replacement = Project("concurrent")
        replacement.update_record(self.second_key, ResultRecord())
        before = self.metadata.read_bytes()

        self.assertNotEqual(replacement.records.project_id, old_id)
        with self.assertRaises(ProjectConflictError):
            self.second.update_record(self.first_key, ResultRecord())
        self.assertEqual(self.metadata.read_bytes(), before)

    def test_old_remove_cannot_delete_a_reset_project(self):
        replacement = Project("concurrent", reset_project=True)
        replacement.update_record(self.second_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()

        with self.assertRaises(ProjectConflictError):
            self.first.remove()
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(
            Project("concurrent").records.project_id, replacement.records.project_id
        )

    def test_old_record_removal_cannot_change_replacement(self):
        replacement = Project("concurrent", reset_project=True)
        replacement.update_record(self.first_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()

        with self.assertRaises(ProjectConflictError):
            self.first.remove_record(self.first_key)
        self.assertEqual(self.metadata.read_bytes(), before)

    def test_deleted_project_is_not_recreated_by_an_old_update(self):
        self.first.remove()

        with self.assertRaises((ProjectConflictError, ValueError)):
            self.second.update_record(self.second_key, ResultRecord())
        self.assertFalse(self.first.project_path.exists())

    def test_project_lock_survives_removal_and_reset(self):
        lock_path = self.storage / ".project-locks" / "concurrent"
        # Some filesystems change reported IDs on acquire. Compare the live
        # handle with the pathname; unlink/recreate would separate the two.
        with lock_path.open("rb") as original:
            self.first.remove()
            self.assertTrue(lock_path.is_file())
            self.assertTrue(os.path.samestat(lock_path.stat(), os.fstat(original.fileno())))
            Project("concurrent")
            Project("concurrent", reset_project=True)
            self.assertTrue(lock_path.is_file())
            self.assertTrue(os.path.samestat(lock_path.stat(), os.fstat(original.fileno())))

    def test_exclusive_open_keeps_existing_records_and_metadata(self):
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()

        with self.assertRaisesRegex(ValueError, "already exists"):
            Project("concurrent", load_existing=False)
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.first_key: ResultRecord(status="success")},
        )

    def test_equivalent_safe_names_share_metadata_and_lock(self):
        first = Project("alias name")
        second = Project("alias-name")
        self.assertEqual(first.project_path, second.project_path)
        self.assertEqual(first.records.project_id, second.records.project_id)

        first.update_record(self.first_key, ResultRecord())
        second.update_record(self.second_key, ResultRecord())
        self.assertEqual(
            Project("alias name").records.generation,
            {self.first_key: ResultRecord(), self.second_key: ResultRecord()},
        )
        self.assertTrue((self.storage / ".project-locks" / "alias-name").is_file())

    def test_stale_project_removal_preserves_new_peer_records(self):
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()
        with self.assertRaises(ProjectConflictError):
            self.second.remove()
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertTrue(self.first.project_path.is_dir())
