"""Hugging Face dataset revision handling, without Hub access."""

import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset, DatasetDict

from evalsense.datasets import DatasetManager
from evalsense.datasets.managers import huggingface


class HuggingFaceRevisionTests(unittest.TestCase):
    def test_factory_uses_main_when_revision_is_omitted(self):
        name = "example/notes"
        data = DatasetDict({"test": Dataset.from_dict({"input": ["note"]})})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(huggingface, "repo_exists", return_value=True),
            patch.object(huggingface, "load_dataset", return_value=data) as load,
        ):
            manager = DatasetManager.create(name, splits=["test"], data_dir=tmp)
            manager.retrieve()

            load.assert_called_once_with(name, revision="main")
            self.assertEqual(manager.record.version, "main")

    def test_split_discovery_and_retrieval_use_the_same_revision(self):
        name = "example/notes"
        commit = "a1b2c3d4" * 5
        for revision, expected in [
            (None, "main"),
            ("", "main"),
            ("default", "default"),
            ("v1.2", "v1.2"),
            (commit, commit),
        ]:
            with (
                self.subTest(revision=revision),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    huggingface, "get_dataset_split_names", return_value=["test"]
                ) as discover,
                patch.object(
                    huggingface,
                    "load_dataset",
                    return_value=DatasetDict(
                        {"test": Dataset.from_dict({"input": ["note"]})}
                    ),
                ) as load,
            ):
                manager = huggingface.HuggingFaceDatasetManager(
                    name, version=revision, data_dir=tmp
                )
                manager.retrieve()

                discover.assert_called_once_with(name, revision=expected)
                load.assert_called_once_with(name, revision=expected)
                self.assertEqual(manager.record.version, expected)

    def test_missing_explicit_revision_does_not_fall_back_to_main(self):
        name = "example/notes"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(huggingface, "repo_exists", return_value=True),
            patch.object(huggingface, "get_dataset_split_names") as discover,
            patch.object(
                huggingface, "load_dataset", side_effect=FileNotFoundError("missing")
            ) as load,
        ):
            manager = DatasetManager.create(
                name, splits=["test"], version="missing", data_dir=tmp
            )
            with self.assertRaises(FileNotFoundError):
                manager.load()

            discover.assert_not_called()
            load.assert_called_once_with(name, revision="missing")
            self.assertFalse(manager.is_retrieved())
