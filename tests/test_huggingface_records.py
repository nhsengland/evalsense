"""End-to-end checks for revision identity in projects and the Web UI."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset, DatasetDict
from inspect_ai.solver import generate

from evalsense.datasets import DatasetManager
from evalsense.datasets.managers import huggingface
from evalsense.evaluation import ExperimentConfig
from evalsense.generation import GenerationSteps, ModelConfig
from evalsense.workflow import Pipeline, Project


class HuggingFaceRecordTests(unittest.TestCase):
    def test_reopened_project_reuses_main_but_not_a_literal_default_branch(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp) / "projects"),
            patch.object(huggingface, "repo_exists", return_value=True),
            patch.object(huggingface, "load_dataset") as load,
        ):
            # Even identical rows on different revisions need distinct records.
            load.return_value = DatasetDict(
                {
                    "test": Dataset.from_dict(
                        {"id": [1], "input": ["note"], "target": ["yes"]}
                    )
                }
            )

            def experiment(version: str | None = None) -> ExperimentConfig:
                manager = DatasetManager.create(
                    "example/notes", splits=["test"], version=version, data_dir=tmp
                )
                return ExperimentConfig(
                    manager,
                    GenerationSteps("generate", generate()),
                    ModelConfig("mockllm/model"),
                )

            def run(config: ExperimentConfig):
                Pipeline(config, Project("revisions")).generate(
                    show_progress=False,
                    eval_kwargs={"display": "none", "log_format": "json"},
                )

            main = experiment("main")
            run(main)
            original = Project("revisions").get_record(main.generation_record)
            assert original is not None and original.log_location is not None
            self.assertEqual(original.status, "success")

            implicit = experiment()
            run(implicit)
            reopened = Project("revisions")
            self.assertEqual(reopened.get_record(implicit.generation_record), original)

            other = experiment("default")
            self.assertIsNone(reopened.get_record(other.generation_record))
            run(other)
            saved = Project("revisions")
            branch = saved.get_record(other.generation_record)
            assert branch is not None and branch.log_location is not None
            self.assertEqual(branch.status, "success")
            self.assertNotEqual(branch.log_location, original.log_location)
            self.assertEqual(saved.get_record(main.generation_record), original)
            self.assertEqual(len(saved.records.generation), 2)

    @unittest.skipUnless(
        importlib.util.find_spec("gradio"), "webui extra not installed"
    )
    def test_webui_blank_and_explicit_versions(self):
        from evalsense.webui.execution import get_dataset_manager
        from evalsense.webui.state import get_initial_state
        from evalsense.webui.utils import empty_is_none_parser_for

        state = get_initial_state()
        state["dataset_name"] = "example/notes"
        state["dataset_splits"] = ["test"]
        parse = empty_is_none_parser_for(str)
        with patch.object(huggingface, "repo_exists", return_value=True):
            for field, expected in [("", "main"), ("default", "default"), ("v1", "v1")]:
                with self.subTest(field=field):
                    state["dataset_version"] = parse(field)
                    self.assertEqual(
                        get_dataset_manager(state).record.version, expected
                    )
