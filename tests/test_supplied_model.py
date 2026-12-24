"""Generation settings recorded for named and preconstructed Inspect models."""

import json
from unittest import TestCase
from unittest.mock import Mock

from inspect_ai.model import GenerateConfig, get_model

from evalsense.generation import ModelConfig
from evalsense.workflow import Pipeline, Project
from test_model_config import experiment


class SuppliedModelTests(TestCase):
    def test_rejects_ignored_temperature_without_changing_the_model(self):
        model = get_model(
            "mockllm/model", config=GenerateConfig(temperature=0.9), memoize=False
        )
        with self.assertRaisesRegex(ValueError, "generation_args"):
            ModelConfig(model, generation_args={"temperature": 0.0})
        self.assertEqual(model.config.temperature, 0.9)

    def test_record_matches_loaded_settings_for_both_model_paths(self):
        model = get_model(
            "mockllm/model",
            config=GenerateConfig(temperature=0.0, max_tokens=16),
            memoize=False,
        )
        for config in (
            ModelConfig(
                "mockllm/model", generation_args={"temperature": 0.0, "max_tokens": 16}
            ),
            ModelConfig(model),
            ModelConfig(model, generation_args={"temperature": 0.0}),
        ):
            with self.subTest(model=config.name, requested=config.generation_args):
                pipeline = Pipeline(experiment(config), Mock(spec=Project))
                loaded = pipeline._load_model(config)
                if config.model is model:
                    self.assertIs(loaded, model)
                recorded = json.loads(config.record.generation_args_json)
                self.assertEqual(recorded, {"temperature": 0.0, "max_tokens": 16})
                self.assertEqual(recorded["temperature"], loaded.config.temperature)
                self.assertEqual(recorded["max_tokens"], loaded.config.max_tokens)
