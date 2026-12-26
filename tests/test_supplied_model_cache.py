"""Supplied generators and judges must not reuse legacy requested-only settings."""

from unittest import TestCase

from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import exact

from evalsense.evaluation import Evaluator
from evalsense.generation import ModelConfig
from evalsense.utils.cache import fingerprint
from test_model_config import experiment


def supplied(temperature: float, connections: int = 2) -> ModelConfig:
    return ModelConfig(
        get_model(
            "mockllm/model",
            config=GenerateConfig(temperature=temperature, max_connections=connections),
            memoize=False,
        )
    )


class SuppliedModelCacheTests(TestCase):
    def test_legacy_generator_cannot_collide_with_verified_settings(self):
        exp = experiment(supplied(0.0))
        record = exp.generation_record
        # A run requesting 0.0 but using 0.9 could have exactly this model record.
        legacy = record.model_copy(
            update={"generator_fingerprint": exp.generation_steps.cache_key}
        )
        self.assertNotEqual(record, legacy)
        self.assertNotEqual(record.generation_id, legacy.generation_id)

        named = experiment(ModelConfig("mockllm/model"))
        self.assertEqual(
            named.generation_record.generator_fingerprint,
            named.generation_steps.cache_key,
        )

    def test_legacy_judge_key_changes_only_for_supplied_models(self):
        for config in (None, ModelConfig("mockllm/model"), supplied(0.0)):
            judge = Evaluator("judge", exact(), model_config=config, version="v1")
            legacy = fingerprint(
                {"scorer": judge.scorer, "model": config.record if config else None},
                version=judge.version,
            )
            if config is None or isinstance(config.model, str):
                self.assertEqual(judge.cache_key, legacy)
            else:
                self.assertNotEqual(judge.cache_key, legacy)

    def test_only_generation_settings_affect_reuse(self):
        def records(generator, judge):
            exp = experiment(generator, Evaluator("judge", exact(), model_config=judge))
            return exp.generation_record, exp.evaluation_record

        original = records(supplied(0.0), supplied(0.4))
        self.assertEqual(original, records(supplied(0.0, 8), supplied(0.4, 8)))
        changed_judge = records(supplied(0.0), supplied(0.9))
        self.assertEqual(original[0], changed_judge[0])
        self.assertNotEqual(original[1], changed_judge[1])
        changed_generator = records(supplied(0.9), supplied(0.4))
        self.assertNotEqual(original[0], changed_generator[0])
        self.assertNotEqual(original[1], changed_generator[1])
