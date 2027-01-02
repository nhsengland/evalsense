"""Revision-specific Hugging Face caches with real on-disk datasets."""

import tempfile
import unittest
from unittest.mock import call, patch

from datasets import Dataset, DatasetDict

from evalsense.datasets import DatasetManager
from evalsense.datasets.managers import huggingface


def notes(text: str) -> DatasetDict:
    return DatasetDict({"test": Dataset.from_dict({"input": [text]})})


class HuggingFaceCacheTests(unittest.TestCase):
    def test_omitted_revision_does_not_reuse_or_replace_default_branch(self):
        name = "example/notes"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(huggingface, "repo_exists", return_value=True),
            patch.object(
                huggingface, "load_dataset", side_effect=[notes("old"), notes("new")]
            ) as load,
        ):

            def manager(version: str | None = None) -> DatasetManager:
                return DatasetManager.create(
                    name, splits=["test"], version=version, data_dir=tmp
                )

            self.assertEqual(manager("default").load()[0]["input"], "old")
            self.assertEqual(manager().load()[0]["input"], "new")
            self.assertEqual(manager("main").load(retrieve=False)[0]["input"], "new")
            self.assertEqual(manager("default").load(retrieve=False)[0]["input"], "old")
            self.assertEqual(
                load.call_args_list,
                [call(name, revision="default"), call(name, revision="main")],
            )

    def test_factory_reuses_main_downloaded_by_direct_constructor(self):
        name = "example/notes"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(huggingface, "repo_exists", return_value=True),
            patch.object(
                huggingface, "load_dataset", return_value=notes("cached")
            ) as load,
        ):
            direct = huggingface.HuggingFaceDatasetManager(
                name, splits=["test"], data_dir=tmp
            )
            direct.retrieve()
            reopened = DatasetManager.create(name, splits=["test"], data_dir=tmp)
            self.assertEqual(reopened.load()[0]["input"], "cached")
            load.assert_called_once_with(name, revision="main")
