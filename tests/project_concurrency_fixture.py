"""Small synthetic records for metadata transaction tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evalsense.datasets import DatasetRecord
from evalsense.evaluation import GenerationRecord
from evalsense.generation import ModelRecord
from evalsense.workflow import Project


def generation_key(name="first"):
    return GenerationRecord(
        dataset_record=DatasetRecord(name="fixture", version="1", splits=("test",)),
        generator_name=name, task_name="test",
        model_record=ModelRecord(name="mockllm/model"),
    )


class ProjectConcurrencyFixture(unittest.TestCase):
    def setUp(self):
        self.storage = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("evalsense.workflow.project.PROJECTS_PATH", self.storage))
        self.first = Project("concurrent")
        self.second = Project("concurrent")
        self.first_key = generation_key()
        self.second_key = generation_key("second")

    @property
    def metadata(self):
        return self.first.project_path / Project.METADATA_FILE
