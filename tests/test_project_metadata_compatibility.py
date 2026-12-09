"""Legacy metadata and revision checks retain their persisted meaning."""

import json
from unittest.mock import patch

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project, ProjectConflictError
from project_concurrency_fixture import ProjectConcurrencyFixture


class ProjectMetadataCompatibilityTests(ProjectConcurrencyFixture):
    def make_legacy_project(self):
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        legacy = json.loads(self.metadata.read_text())
        for field in ("project_id", "revision", "record_revisions"):
            legacy.pop(field)
        contents = json.dumps(legacy, indent=2).encode("utf-8")
        self.metadata.write_bytes(contents)
        return contents

    def test_legacy_project_load_does_not_rewrite_metadata(self):
        contents = self.make_legacy_project()
        loaded = Project("concurrent")
        self.assertEqual(self.metadata.read_bytes(), contents)
        self.assertIsNone(loaded.records.project_id)
        self.assertEqual(loaded.records.revision, 0)
        self.assertEqual(loaded.records.record_revisions, {})
        self.assertEqual(
            loaded.records.generation[self.first_key], ResultRecord(status="success")
        )

    def test_legacy_instances_merge_independent_first_updates(self):
        self.make_legacy_project()
        first = Project("concurrent")
        second = Project("concurrent")
        evaluation_key = self.first_key.get_evaluation_record("exact")
        first.update_record(self.second_key, ResultRecord(status="error"))
        second.update_record(evaluation_key, ResultRecord(status="success"))
        reopened = Project("concurrent")
        self.assertIsNone(reopened.records.project_id)
        self.assertEqual(
            reopened.records.generation,
            {
                self.first_key: ResultRecord(status="success"),
                self.second_key: ResultRecord(status="error"),
            },
        )
        self.assertEqual(
            reopened.records.evaluation,
            {evaluation_key: ResultRecord(status="success")},
        )
        self.assertEqual(reopened.records.revision, 2)

    def test_project_identity_revisions_and_tombstones_survive_reopening(self):
        project_id = self.first.records.project_id
        self.assertIsNotNone(project_id)
        first_revision = self.first.update_record(self.first_key, ResultRecord())
        self.first.remove_record(self.first_key)
        tombstones = self.first.records.record_revisions.copy()
        second_revision = self.first.update_record(self.second_key, ResultRecord())
        before = self.metadata.read_bytes()
        reopened = Project("concurrent")
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(reopened.records.project_id, project_id)
        self.assertEqual(reopened.records.revision, second_revision)
        self.assertEqual(len(tombstones), 1)
        self.assertEqual(set(tombstones.values()), {first_revision + 1})
        self.assertEqual(len(reopened.records.record_revisions), 2)
        for identity, revision in tombstones.items():
            self.assertEqual(reopened.records.record_revisions[identity], revision)
        self.assertNotIn(self.first_key, reopened.records.generation)

    def test_revision_keys_are_independent_of_package_versions(self):
        with patch(
            "evalsense.utils.cache._implementation_versions",
            return_value={"evalsense": "old", "inspect-ai": "old"},
        ):
            self.first.update_record(self.first_key, ResultRecord())
        before = self.metadata.read_bytes()
        with patch(
            "evalsense.utils.cache._implementation_versions",
            return_value={"evalsense": "new", "inspect-ai": "new"},
        ):
            with self.assertRaises(ProjectConflictError):
                self.second.update_record(self.first_key, ResultRecord(status="success"))
        self.assertEqual(self.metadata.read_bytes(), before)

    def test_generation_and_evaluation_have_distinct_revision_keys(self):
        evaluation_key = self.first_key.get_evaluation_record("exact")
        generation_revision = self.first.update_record(self.first_key, ResultRecord())
        evaluation_revision = self.first.update_record(evaluation_key, ResultRecord())
        saved = json.loads(self.metadata.read_text())
        self.assertEqual(len(saved["record_revisions"]), 2)
        self.assertEqual(
            set(saved["record_revisions"].values()),
            {generation_revision, evaluation_revision},
        )

    def test_malformed_revisions_are_rejected_without_overwriting_metadata(self):
        baseline = json.loads(self.metadata.read_text())
        malformed = [
            {"revision": -1},
            {"revision": True},
            {"revision": "1"},
            {"revision": 1, "record_revisions": {"record": 0}},
            {"revision": 1, "record_revisions": {"record": -1}},
            {"revision": 1, "record_revisions": {"record": 2}},
            {"revision": 1, "record_revisions": {"record": True}},
            {"revision": 1, "record_revisions": {"record": "1"}},
        ]
        for fields in malformed:
            with self.subTest(fields=fields):
                contents = json.dumps({**baseline, **fields}).encode("utf-8")
                self.metadata.write_bytes(contents)
                with self.assertRaises(ValueError):
                    self.first.update_record(self.first_key, ResultRecord())
                self.assertEqual(self.metadata.read_bytes(), contents)
                self.assertEqual(
                    list(self.first.project_path.glob(".metadata-*.tmp")), []
                )

    def test_regressing_project_revision_cannot_replace_newer_observed_state(self):
        old_metadata = self.metadata.read_bytes()
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        records = self.first.records.model_copy(deep=True)
        self.metadata.write_bytes(old_metadata)
        with self.assertRaises(ProjectConflictError):
            self.first.update_record(self.second_key, ResultRecord())
        self.assertEqual(self.metadata.read_bytes(), old_metadata)
        self.assertEqual(self.first.records, records)

    def test_private_save_cannot_publish_a_stale_whole_project_snapshot(self):
        self.first.update_record(self.first_key, ResultRecord(status="success"))
        before = self.metadata.read_bytes()
        self.second.records.generation[self.second_key] = ResultRecord(status="error")
        with self.assertRaisesRegex(RuntimeError, "update_record"):
            self.second._save()
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.first_key: ResultRecord(status="success")},
        )
