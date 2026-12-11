"""Split loading cannot manufacture a successful classification result."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import ClassLabel, Dataset, Features
from inspect_ai.dataset import FieldSpec
from inspect_ai.log import EvalLog
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    exact,
    scorer,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from dataset_label_fixture import label_split, write_splits
from test_dataset_label_preprocessing import with_decoded_targets
from evalsense.datasets.managers.huggingface import HuggingFaceDatasetManager
from evalsense.evaluation import Evaluator, ExperimentConfig
from evalsense.generation import GenerationSteps, ModelConfig
from evalsense.tasks import TaskPreprocessor
from evalsense.workflow import Pipeline, Project


@scorer(metrics=[accuracy()])
def classification_accuracy() -> Scorer:
    exact_match = exact()

    async def score(state: TaskState, target: Target) -> Score:
        result = await exact_match(state, target)
        assert result is not None
        return result

    return score


def classification_experiment(
    manager: HuggingFaceDatasetManager,
    names: list[str],
    mode: str,
    calls: list[str],
) -> ExperimentConfig:
    @solver
    def fixed_class_predictions(names: list[str], mode: str) -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            calls.append(str(state.sample_id))
            # Predictions come from the independent input column, never the target.
            assert isinstance(state.input, str)
            prediction = state.input
            if mode == "wrong":
                prediction = names[(names.index(prediction) + 1) % len(names)]
            state.output = ModelOutput.from_content(model="fixture", content=prediction)
            return state

        return solve

    return ExperimentConfig(
        manager,
        GenerationSteps(
            "fixed class predictions", fixed_class_predictions(names, mode), version="1"
        ),
        ModelConfig("mockllm/model"),
        task_preprocessor=TaskPreprocessor(
            "decode classes", with_decoded_targets, version="1"
        ),
        field_spec=FieldSpec(input="input", target="reference", id="id"),
        evaluator=Evaluator("class accuracy", classification_accuracy(), version="1"),
    )


def classification_log(experiment: ExperimentConfig, project: Project) -> EvalLog:
    Pipeline(experiment, project).run(
        show_progress=False,
        eval_kwargs={"display": "none", "log_format": "json"},
    )
    log = project.get_log(experiment.evaluation_record)
    assert log is not None
    return log


class DatasetLabelScoringTests(unittest.TestCase):
    def check_ranking(
        self, directory: str, splits: dict[str, Dataset], names: list[str]
    ):
        expected = {
            str(sample_id): str(prediction)
            for split in splits.values()
            for sample_id, prediction in zip(split["id"], split["input"], strict=True)
        }
        manager = write_splits(directory, splits)
        with patch(
            "evalsense.workflow.project.PROJECTS_PATH", Path(directory) / "projects"
        ):
            project = Project("classification-accuracy")
            for mode, expected_accuracy in (("faithful", 1.0), ("wrong", 0.0)):
                with self.subTest(mode=mode):
                    calls: list[str] = []
                    experiment = classification_experiment(manager, names, mode, calls)
                    log = classification_log(experiment, project)
                    self.assertEqual(log.status, "success")
                    self.assertCountEqual(calls, list(expected))
                    assert log.results is not None
                    self.assertEqual(
                        log.results.scores[0].metrics["accuracy"].value,
                        expected_accuracy,
                    )
                    assert log.samples is not None
                    self.assertEqual(len(log.samples), len(expected))
                    for sample in log.samples:
                        reference = expected[str(sample.id)]
                        self.assertEqual(sample.target, reference)
                        self.assertEqual(
                            sample.output.completion == reference, mode == "faithful"
                        )
                        assert sample.scores is not None
                        self.assertEqual(
                            next(iter(sample.scores.values())).value,
                            CORRECT if mode == "faithful" else INCORRECT,
                        )

    def test_compatible_splits_preserve_binary_and_multiclass_model_rankings(self):
        cases: list[tuple[list[str], list[int | None], list[str]]] = [
            (["negative", "positive"], [0, 1], ["negative", "positive"]),
            (["high", "low", "medium"], [1, 2, 0], ["low", "medium", "high"]),
        ]
        for names, targets, predictions in cases:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                self.check_ranking(
                    tmp,
                    {
                        "a": label_split(
                            names,
                            targets,
                            ids=[f"a{i}" for i in range(len(targets))],
                            predictions=predictions,
                        ),
                        "b": label_split(
                            names,
                            list(reversed(targets)),
                            ids=[f"b{i}" for i in range(len(targets))],
                            predictions=list(reversed(predictions)),
                        ),
                    },
                    names,
                )

    def test_explicit_semantic_alignment_preserves_original_reference_accuracy(self):
        names = ["negative", "positive"]
        source = {
            "a": label_split(
                names, [0, 1], ids=["a0", "a1"], predictions=["negative", "positive"]
            ),
            "b": label_split(
                list(reversed(names)),
                [1, 0],
                ids=["b0", "b1"],
                predictions=["negative", "positive"],
            ),
        }
        canonical = ClassLabel(names=names)
        canonical_codes = {name: index for index, name in enumerate(names)}
        aligned = {}
        for name, split in source.items():
            original = split.features["target"]
            # The caller remaps through source names before changing the schema.
            aligned[name] = split.map(
                lambda row: {
                    "target": canonical_codes[original.int2str(row["target"])]
                },
                features=Features({**split.features, "target": canonical}),
                load_from_cache_file=False,
            )
        self.assertEqual(list(aligned["b"]["target"]), [0, 1])
        self.assertEqual(list(source["b"]["target"]), [1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            self.check_ranking(tmp, aligned, names)

    def test_incompatible_splits_fail_before_preprocessing_or_evaluation(self):
        names = ["negative", "positive"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp) / "projects"),
        ):
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [0, 1], ids=["a0", "a1"]),
                    "b": label_split(list(reversed(names)), [1, 0], ids=["b0", "b1"]),
                },
            )
            calls: list[str] = []
            experiment = classification_experiment(manager, names, "faithful", calls)
            project = Project("incompatible-labels")
            pipeline = Pipeline(experiment, project)
            with (
                patch.object(TaskPreprocessor, "__call__") as preprocess,
                patch.object(pipeline, "_load_model") as load_model,
                patch("evalsense.workflow.pipeline.eval") as generate,
                patch("evalsense.workflow.pipeline.score") as score,
                self.assertRaises(ValueError),
            ):
                pipeline.run(show_progress=False)
            preprocess.assert_not_called()
            load_model.assert_not_called()
            generate.assert_not_called()
            score.assert_not_called()
            self.assertEqual(calls, [])
            self.assertIsNone(project.get_record(experiment.generation_record))
            self.assertIsNone(project.get_record(experiment.evaluation_record))
            self.assertFalse((manager.version_path / "tasks").exists())
            self.assertFalse(project.generation_log_path.exists())


if __name__ == "__main__":
    unittest.main()
