"""A failed metadata publication preserves the previous complete document."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evalsense.datasets import DatasetRecord
from evalsense.evaluation import GenerationRecord, ResultRecord
from evalsense.generation import ModelRecord
from evalsense.workflow import Project


class AtomicProjectMetadataTests(unittest.TestCase):
    def setUp(self):
        storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("evalsense.workflow.project.PROJECTS_PATH", storage))
        self.project = Project("atomic")
        self.key = GenerationRecord(
            dataset_record=DatasetRecord(name="fixture", version="1", splits=("test",)),
            generator_name="generate", task_name="test",
            model_record=ModelRecord(name="mockllm/model"),
        )
        self.project.update_record(self.key, ResultRecord(status="success"))
        self.metadata = self.project.project_path / Project.METADATA_FILE

    def test_failed_replace_preserves_complete_metadata(self):
        before = self.metadata.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self.project.update_record(self.key, ResultRecord(status="error"))
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(json.loads(before)["generation"][0][1]["status"], "success")
        self.assertEqual(list(self.project.project_path.glob(".metadata-*.tmp")), [])

    def test_failed_flush_preserves_complete_metadata(self):
        before = self.metadata.read_bytes()
        with patch("evalsense.workflow.project.os.fsync", side_effect=OSError("flush failed")):
            with self.assertRaisesRegex(OSError, "flush failed"):
                self.project.update_record(self.key, ResultRecord(status="error"))
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(list(self.project.project_path.glob(".metadata-*.tmp")), [])


    def test_successful_publication_is_not_reported_as_a_cleanup_failure(self):
        unlink = Path.unlink

        def deny_temporary_cleanup(path, *args, **kwargs):
            if path.name.startswith(".metadata-"):
                raise PermissionError("directory permissions changed")
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", autospec=True, side_effect=deny_temporary_cleanup):
            self.project.update_record(self.key, ResultRecord(status="error"))
        saved = json.loads(self.metadata.read_text())
        self.assertEqual(saved["generation"][0][1]["status"], "error")
        self.assertEqual(list(self.project.project_path.glob(".metadata-*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
