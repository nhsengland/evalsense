"""Categorical split validation prevents ground-truth reinterpretation."""

import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset, Features, Value

from dataset_label_fixture import label_split, write_splits


class DatasetClassLabelTests(unittest.TestCase):
    def test_reversed_class_names_are_rejected_with_split_and_column_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(["negative", "positive"], [0, 1]),
                    "b": label_split(["positive", "negative"], [1, 0]),
                },
            )
            with self.assertRaises(ValueError) as caught:
                manager.load(retrieve=False)
            message = str(caught.exception)
            for detail in (
                "ClassLabel",
                "'a'",
                "'b'",
                "['target']",
                "load_as_dict=True",
            ):
                self.assertIn(detail, message)
            self.assertIsNone(manager.dataset)

    def test_identical_class_names_preserve_decoded_targets_and_row_identity(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [0, 1], ids=["a0", "a1"]),
                    "b": label_split(names, [1, 0], ids=["b0", "b1"]),
                },
            )
            loaded = manager.load(retrieve=False)
            self.assertEqual(list(loaded["id"]), ["a0", "a1", "b0", "b1"])
            self.assertEqual(
                loaded.features["target"].int2str(list(loaded["target"])),
                ["negative", "positive", "positive", "negative"],
            )
            self.assertIs(manager.dataset, loaded)

    def test_all_selected_schemas_are_checked_before_any_cast(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [0]),
                    "b": label_split(names, [1]),
                    "c": label_split(list(reversed(names)), [0]),
                },
            )
            with patch.object(Dataset, "cast") as cast:
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)
                cast.assert_not_called()

    def test_categorical_and_integer_features_are_rejected_in_both_orders(self):
        labelled = label_split(["negative", "positive"], [0])
        plain = Dataset.from_dict(
            {"id": ["0"], "input": ["negative"], "target": [0]},
            features=Features(
                {
                    "id": Value("string"),
                    "input": Value("string"),
                    "target": Value("int64"),
                }
            ),
        )
        for first, second in ((labelled, plain), (plain, labelled)):
            with (
                self.subTest(first=first.features),
                tempfile.TemporaryDirectory() as tmp,
            ):
                manager = write_splits(tmp, {"a": first, "b": second})
                with self.assertRaises(ValueError) as caught:
                    manager.load(retrieve=False)
                self.assertIn("['target']", str(caught.exception))

    def test_nested_class_names_are_checked_before_casting(self):
        splits = {
            name: Dataset.from_dict(
                {"answer": [{"label": 0}]},
                features=Features({"answer": {"label": dataset.features["target"]}}),
            )
            for name, dataset in {
                "a": label_split(["negative", "positive"], [0]),
                "b": label_split(["positive", "negative"], [0]),
            }.items()
        }
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(tmp, splits)
            with self.assertRaises(ValueError) as caught:
                manager.load(retrieve=False)
            self.assertIn("['answer']['label']", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
