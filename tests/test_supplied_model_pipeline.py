"""Exercise supplied models through Inspect and the on-disk project cache."""

import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from datasets import Dataset, DatasetDict
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.solver import generate

from evalsense.datasets.managers.huggingface import HuggingFaceDatasetManager
from evalsense.evaluation import ExperimentConfig
from evalsense.generation import GenerationSteps, ModelConfig
from evalsense.workflow import Pipeline, Project


class SuppliedModelPipelineTests(TestCase):
    def test_saved_settings_match_inspect_and_control_reuse_after_reopening(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp) / "projects"),
        ):
            manager = HuggingFaceDatasetManager(
                "fixture", version="v1", splits=["test"], data_dir=tmp
            )
            DatasetDict(
                {
                    "test": Dataset.from_dict(
                        {"id": ["one"], "input": ["hello"], "target": ["yes"]}
                    )
                }
            ).save_to_disk(manager.main_data_path)

            def run(temperature: float, repeat: bool = False):
                model = get_model(
                    "mockllm/model",
                    config=GenerateConfig(temperature=temperature, max_tokens=16),
                    memoize=False,
                )
                config = (
                    ModelConfig(model, generation_args={"temperature": temperature})
                    if repeat
                    else ModelConfig(model)
                )
                exp = ExperimentConfig(
                    manager, GenerationSteps("generate", generate()), config
                )
                record = exp.generation_record
                with patch.object(
                    model.api, "generate", wraps=model.api.generate
                ) as call:
                    Pipeline(exp, Project("run")).generate(
                        show_progress=False,
                        eval_kwargs={"display": "none", "log_format": "json"},
                    )
                    if repeat:
                        call.assert_not_called()
                    else:
                        call.assert_called_once()
                        used = call.call_args.kwargs["config"]
                        self.assertEqual(used.temperature, temperature)
                        self.assertEqual(used.max_tokens, 16)

                project = Project("run")
                saved = next(key for key in project.records.generation if key == record)
                self.assertEqual(
                    json.loads(saved.model_record.generation_args_json),
                    {"temperature": temperature, "max_tokens": 16},
                )
                result = project.get_record(saved)
                assert result is not None and result.log_location
                self.assertEqual(result.status, "success")
                self.assertIsNotNone(project.get_log(saved))
                return result.log_location

            first = run(0.9)
            self.assertEqual(run(0.9, repeat=True), first)
            self.assertNotEqual(run(0.0), first)
            self.assertEqual(len(Project("run").records.generation), 2)
