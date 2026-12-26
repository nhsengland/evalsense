"""Exercise reference preservation and cache reuse with saved generation logs."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inspect_ai.log import write_eval_log

from evalsense.evaluation import ResultRecord
from evalsense.evaluation.evaluators import (
    get_bertscore_evaluator,
    get_bleu_evaluator,
    get_rouge_evaluator,
)
from evalsense.workflow import Pipeline, Project
from metric_fixtures import metric_backend
from test_bleu import source_log
from test_metric_implementation import experiment, fake_metric


class ReferencePipelineTests(unittest.TestCase):
    def test_reference_policy_changes_only_evaluation_identity(self):
        with patch("evaluate.load", side_effect=fake_metric):
            for factory in (
                get_rouge_evaluator,
                get_bleu_evaluator,
                get_bertscore_evaluator,
            ):
                current = factory()
                with self.subTest(evaluator=current.name):
                    assert current.cache_parameters is not None
                    old = current.cache_parameters.copy()
                    old.pop("reference_policy")
                    previous = experiment(replace(current, cache_parameters=old))
                    updated = experiment(current)
                    self.assertEqual(
                        previous.generation_record, updated.generation_record
                    )
                    self.assertNotEqual(
                        previous.evaluation_record, updated.evaluation_record
                    )
                    self.assertEqual(
                        updated.evaluation_record,
                        experiment(factory()).evaluation_record,
                    )

    def test_saved_alternatives_survive_scoring_reopening_and_cache_reuse(self):
        prediction = "one two three four"
        answers = ["five six seven eight", prediction]
        for suffix in ("json", "eval"):
            for name, factory in (
                ("rouge", get_rouge_evaluator),
                ("bleu", get_bleu_evaluator),
            ):
                with (
                    self.subTest(metric=name, suffix=suffix),
                    tempfile.TemporaryDirectory() as tmp,
                    patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp)),
                    metric_backend(name),
                ):
                    exp = experiment(factory())
                    project = Project("references")
                    project.generation_log_path.mkdir(parents=True)
                    path = project.generation_log_path / f"2026_task_original.{suffix}"
                    log = source_log([(prediction, prediction)])
                    assert log.samples
                    log.samples[0].target = answers
                    write_eval_log(log, location=str(path))
                    source = path.read_bytes()
                    project.update_record(
                        exp.generation_record,
                        ResultRecord(status="success", log_location=str(path)),
                    )
                    Pipeline(exp, project).evaluate(show_progress=False)
                    reopened = Project("references")
                    record = reopened.get_record(exp.evaluation_record)
                    assert record
                    self.assertEqual(record.status, "success", record.error_message)
                    saved = reopened.get_log(exp.evaluation_record)
                    assert saved and saved.samples and saved.results
                    sample = saved.samples[0]
                    self.assertEqual(sample.target, answers)
                    assert sample.scores
                    if name == "bleu":
                        sentence = sample.scores["Sentence BLEU"]
                        assert sentence.metadata
                        self.assertEqual(sentence.metadata["reference"], answers)
                        self.assertEqual(sentence.value, 1.0)
                        self.assertEqual(
                            saved.results.scores[0].metrics["BLEU (corpus)"].value, 1.0
                        )
                    else:
                        self.assertEqual(
                            sample.scores["ROUGE"].value,
                            {"ROUGE-1": 1.0, "ROUGE-2": 1.0, "ROUGE-L": 1.0},
                        )
                    with patch("evalsense.workflow.pipeline.score") as score:
                        Pipeline(exp, reopened).evaluate(show_progress=False)
                        score.assert_not_called()
                    self.assertEqual(path.read_bytes(), source)
