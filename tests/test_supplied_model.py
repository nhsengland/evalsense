"""Generation settings recorded for named and preconstructed Inspect models."""

import json
from typing import Any, cast
from unittest import TestCase
from unittest.mock import Mock

from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import exact

from evalsense.evaluation import Evaluator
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

    def test_rechecks_model_before_recording_and_reusing_it(self):
        model = get_model(
            "mockllm/model", config=GenerateConfig(temperature=0.4), memoize=False
        )
        config = ModelConfig(model, generation_args={"temperature": 0.4})
        pipeline = Pipeline(experiment(config), Mock(spec=Project))
        self.assertIs(pipeline._load_model(config), model)
        model.config.temperature = 0.8
        with self.assertRaisesRegex(ValueError, "generation_args"):
            _ = config.record
        with self.assertRaisesRegex(ValueError, "generation_args"):
            pipeline._load_model(config)
        self.assertEqual(model.config.temperature, 0.8)

    def test_rechecks_nested_options_for_generators_and_judges(self):
        for judge in (False, True):
            model = get_model(
                "mockllm/model",
                config=GenerateConfig(stop_seqs=["end"]),
                memoize=False,
            )
            stops = ["end"]
            config = ModelConfig(model, generation_args={"stop_seqs": stops})
            exp = (
                experiment(
                    ModelConfig("mockllm/model"),
                    Evaluator("judge", exact(), model_config=config),
                )
                if judge
                else experiment(config)
            )
            stops.append("private example text")
            project = Mock(spec=Project)
            with (
                self.subTest(judge=judge),
                self.assertRaisesRegex(ValueError, "generation_args") as caught,
            ):
                Pipeline(exp, project)
            self.assertNotIn("private example text", str(caught.exception))
            self.assertEqual(model.config.stop_seqs, ["end"])
            self.assertFalse(project.mock_calls)

    def test_runtime_options_must_match_even_when_excluded_from_identity(self):
        model = get_model(
            "mockllm/model", config=GenerateConfig(max_connections=2), memoize=False
        )
        config = ModelConfig(model, generation_args={"max_connections": 2})
        self.assertEqual(json.loads(config.record.generation_args_json), {})
        with self.assertRaisesRegex(ValueError, "generation_args"):
            ModelConfig(model, generation_args={"max_connections": 8})

    def test_rejects_unset_or_unknown_options(self):
        model = get_model("mockllm/model", config=GenerateConfig(), memoize=False)
        for options in ({"temperature": 0.0}, {"unknown_option": None}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "generation_args"),
            ):
                ModelConfig(model, generation_args=cast(Any, options))
