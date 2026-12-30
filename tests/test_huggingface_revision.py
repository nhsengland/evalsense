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
