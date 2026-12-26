"""Rescore saved generations when the ternary QAGS protocol changes."""

from dataclasses import replace
from pathlib import Path
import tempfile
from typing import Literal
import unittest
from unittest.mock import patch

from inspect_ai.log import write_eval_log
from inspect_ai.scorer import Score

from evalsense.evaluation import Evaluator, ResultRecord
from evalsense.evaluation.evaluators import get_qags_evaluator
from evalsense.evaluation.judge_prompt import PROTOCOL
from evalsense.generation import ModelConfig
from evalsense.workflow import Pipeline, Project
from test_metric_implementation import experiment, source_log
from test_qags import FixtureConfig, model_with


def evaluator_pair(
    mode: Literal["ternary", "exact", "judge"],
) -> tuple[Evaluator, Evaluator]:
    config = FixtureConfig(mode, logprobs=False)
    current = get_qags_evaluator(
        config=config, model_config=ModelConfig("mockllm/judge"), version="fixture"
    )
    # Reconstruct the previous cache parameters with the same prompts and judge.
    previous = replace(
        current,
        cache_parameters={
            "method": "qags",
            "judge_input_protocol": PROTOCOL,
            "input_screen": None,
            "config": {"implementation": type(config), "parameters": vars(config)},
            "metrics": None,
        },
    )
    return previous, current


class QagsProtocolTests(unittest.TestCase):
    def test_only_ternary_changes_evaluation_identity(self):
        old, new = evaluator_pair("ternary")
        self.assertEqual(
            experiment(old).generation_record, experiment(new).generation_record
        )
        self.assertNotEqual(old.cache_key, new.cache_key)
        self.assertEqual(new.cache_key, evaluator_pair("ternary")[1].cache_key)
        for mode in ("exact", "judge"):
            with self.subTest(mode=mode):
                old, new = evaluator_pair(mode)
                self.assertEqual(old.cache_key, new.cache_key)

    def test_reopening_reuses_new_scores_and_preserves_historical_logs(self):
        old, new = evaluator_pair("ternary")
        previous = experiment(old).evaluation_record
        current = experiment(new)
        for suffix in ("json", "eval"):
            with (
                self.subTest(suffix=suffix),
                tempfile.TemporaryDirectory() as directory,
                patch("evalsense.workflow.project.PROJECTS_PATH", Path(directory)),
            ):
                project = Project("qags")
                project.generation_log_path.mkdir(parents=True)
                source = project.generation_log_path / f"2026_fixture.{suffix}"
                log = source_log()
                write_eval_log(log, location=str(source))
                project.update_record(
                    current.generation_record,
                    ResultRecord(status="success", log_location=str(source)),
                )
                # Seed a successful no/no score under the earlier protocol.
                record = project.get_record(
                    previous, init_eval_record_from_generations=True
                )
                assert record and record.log_location and log.samples
                historical = Path(record.log_location)
                log.samples[0].scores = {
                    old.name: Score(
                        value={
                            f"{old.name} Coverage": 0.0,
                            f"{old.name} Groundedness": 0.0,
                            f"{old.name} Accuracy": 1.0,
                        },
                        metadata={"evaluation_protocol": "evalsense.qags-derived.v2"},
                    )
                }
                write_eval_log(log, location=str(historical))
                project.update_record(
                    previous, record.model_copy(update={"status": "success"})
                )
                original = source.read_bytes(), historical.read_bytes()

                judge = model_with("Is it open?", "Is it open?", "no", "no")
                with patch.object(Pipeline, "_load_model", return_value=judge):
                    Pipeline(current, project).evaluate(show_progress=False)
                reopened = Project("qags")
                saved = reopened.get_log(current.evaluation_record)
                assert saved and saved.samples and saved.samples[0].scores
                score = next(iter(saved.samples[0].scores.values()))
                self.assertEqual(
                    score.value,
                    {
                        f"{new.name} Coverage": 1.0,
                        f"{new.name} Groundedness": 1.0,
                        f"{new.name} Accuracy": 1.0,
                    },
                )
                assert score.metadata
                self.assertEqual(score.metadata["judge_input_protocol"], PROTOCOL)
                self.assertFalse(score.metadata["judge_input_screening"])
                self.assertEqual(
                    score.metadata["evaluation_protocol"], "evalsense.qags-derived.v3"
                )
                with patch.object(Pipeline, "_load_model") as load:
                    Pipeline(current, reopened).evaluate(show_progress=False)
                    load.assert_not_called()
                self.assertEqual(
                    (source.read_bytes(), historical.read_bytes()), original
                )
