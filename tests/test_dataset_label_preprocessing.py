"""Categorical reference meanings survive task construction."""

import tempfile
import unittest

from datasets import ClassLabel, Dataset
from inspect_ai.dataset import FieldSpec, Sample

from dataset_label_fixture import label_split, write_splits
from evalsense.datasets.dataset_manager import DatasetManager
from evalsense.tasks import DefaultTaskPreprocessor, TaskPreprocessor


def with_decoded_targets(
    hf_dataset: Dataset, dataset_manager: DatasetManager
) -> Dataset:
    """Decode explicitly; the default preprocessor transports stored integers."""
    label = hf_dataset.features["target"]
    assert isinstance(label, ClassLabel)
    return hf_dataset.add_column(
        "reference", [label.int2str(value) for value in hf_dataset["target"]]
    )


class DatasetLabelPreprocessingTests(unittest.TestCase):
    def test_explicit_decoding_preserves_reference_names_and_original_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(
                        ["negative", "positive"], [0, 1], ids=["a0", "a1"]
                    ),
                    "b": label_split(
                        ["negative", "positive"], [1, 0], ids=["b0", "b1"]
                    ),
                },
            )
            loaded = manager.load(retrieve=False)
            preprocessor = TaskPreprocessor(
                "decode classes", with_decoded_targets, version="1"
            )
            samples = preprocessor(
                loaded,
                manager,
                field_spec=FieldSpec(
                    input="input", target="reference", id="id", metadata=["target"]
                ),
            )
            self.assertEqual(
                [sample.id for sample in samples], ["a0", "a1", "b0", "b1"]
            )
            self.assertEqual(
                [sample.target for sample in samples],
                ["negative", "positive", "positive", "negative"],
            )
            self.assertEqual(
                [sample.metadata for sample in samples],
                [{"target": code} for code in [0, 1, 1, 0]],
            )
            self.assertEqual(list(loaded["target"]), [0, 1, 1, 0])
            self.assertEqual(loaded.features["target"].names, ["negative", "positive"])
            self.assertNotIn("reference", loaded.column_names)

    def test_record_mapper_decodes_with_the_loaded_class_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(
                        ["positive", "negative"], [0, 1], ids=["a0", "a1"]
                    ),
                    "b": label_split(
                        ["positive", "negative"], [1, 0], ids=["b0", "b1"]
                    ),
                },
            )
            loaded = manager.load(retrieve=False)
            label = loaded.features["target"]
            received = []

            def mapper(row):
                received.append(row["target"])
                return Sample(
                    id=row["id"],
                    input=row["input"],
                    target=label.int2str(row["target"]),
                )

            samples = DefaultTaskPreprocessor()(loaded, manager, field_spec=mapper)
            self.assertEqual(received, [0, 1, 1, 0])
            self.assertEqual(
                [sample.target for sample in samples],
                ["positive", "negative", "negative", "positive"],
            )

    def test_dictionary_splits_use_their_own_mapping_with_cached_task_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(
                        ["negative", "positive"], [0, 1], ids=["a0", "a1"]
                    ),
                    "b": label_split(
                        ["positive", "negative"], [1, 0], ids=["b0", "b1"]
                    ),
                },
            )
            splits = manager.load(retrieve=False, load_as_dict=True)
            preprocessor = TaskPreprocessor(
                "decode classes", with_decoded_targets, version="1"
            )
            locations = {}
            for _ in range(2):
                for name, split in splits.items():
                    samples = preprocessor(
                        split,
                        manager,
                        field_spec=FieldSpec(
                            input="input", target="reference", id="id"
                        ),
                    )
                    self.assertEqual(
                        [sample.target for sample in samples], ["negative", "positive"]
                    )
                    self.assertEqual(
                        [sample.id for sample in samples], [f"{name}0", f"{name}1"]
                    )
                    if name in locations:
                        self.assertEqual(samples.location, locations[name])
                    locations[name] = samples.location
            self.assertNotEqual(locations["a"], locations["b"])

    def test_unicode_and_multiclass_names_reach_samples_without_normalisation(self):
        names = ["Not assessed", "positive ✓", "negative / uncertain"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [2, 0], ids=["a0", "a1"]),
                    "b": label_split(names, [1, 2], ids=["b0", "b1"]),
                },
            )
            samples = TaskPreprocessor(
                "decode classes", with_decoded_targets, version="1"
            )(
                manager.load(retrieve=False),
                manager,
                field_spec=FieldSpec(input="input", target="reference", id="id"),
            )
            self.assertEqual(
                [sample.target for sample in samples],
                [
                    "negative / uncertain",
                    "Not assessed",
                    "positive ✓",
                    "negative / uncertain",
                ],
            )


if __name__ == "__main__":
    unittest.main()
