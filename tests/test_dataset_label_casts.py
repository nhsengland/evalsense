"""Safe split loading retains compatible casts and categorical missing values."""

import tempfile
import unittest

from datasets import ClassLabel, Dataset, Features, Value

from dataset_label_fixture import label_split, write_splits


class DatasetLabelCastTests(unittest.TestCase):
    def test_non_categorical_splits_keep_existing_schema_casts(self):
        first = Dataset.from_dict(
            {"count": [7], "answer": ["yes"]},
            features=Features({"count": Value("int64"), "answer": Value("string")}),
        )
        second = Dataset.from_dict(
            {"count": [9], "answer": ["no"]},
            features=Features(
                {"count": Value("int32"), "answer": Value("large_string")}
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(tmp, {"a": first, "b": second}).load(retrieve=False)
            self.assertEqual(loaded.features, first.features)
            self.assertEqual(
                loaded.to_dict(), {"count": [7, 9], "answer": ["yes", "no"]}
            )

    def test_matching_labels_allow_non_categorical_columns_to_be_cast(self):
        def split(dtype, count, target):
            return Dataset.from_dict(
                {"count": [count], "target": [target]},
                features=Features(
                    {
                        "count": Value(dtype),
                        "target": ClassLabel(names=["negative", "positive"]),
                    }
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(
                tmp,
                {"a": split("int64", 7, 1), "b": split("int32", 9, 0)},
            ).load(retrieve=False)
            self.assertEqual(loaded.features["count"], Value("int64"))
            self.assertEqual(list(loaded["count"]), [7, 9])
            self.assertEqual(
                [
                    loaded.features["target"].int2str(value)
                    for value in loaded["target"]
                ],
                ["positive", "negative"],
            )

    def test_different_classlabel_ids_do_not_change_label_meanings(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(
                tmp,
                {
                    "a": label_split(names, [1], label_id="training-label"),
                    "b": label_split(names, [0], label_id="validation-label"),
                },
            ).load(retrieve=False)
            self.assertEqual(
                [
                    loaded.features["target"].int2str(value)
                    for value in loaded["target"]
                ],
                ["positive", "negative"],
            )

    def test_null_and_unknown_label_values_are_preserved(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(
                tmp,
                {
                    "a": label_split(names, [None, -1, 1]),
                    "b": label_split(names, [0, None, -1]),
                },
            ).load(retrieve=False)
            self.assertEqual(list(loaded["target"]), [None, -1, 1, 0, None, -1])
            self.assertEqual(loaded.features["target"].names, names)

    def test_empty_splits_keep_the_shared_classlabel_definition(self):
        names = ["negative", "positive"]
        cases: list[tuple[list[int | None], list[int | None]]] = [
            ([], [1]),
            ([0], []),
            ([], []),
        ]
        for first_labels, second_labels in cases:
            with self.subTest(first=first_labels, second=second_labels):
                with tempfile.TemporaryDirectory() as tmp:
                    loaded = write_splits(
                        tmp,
                        {
                            "a": label_split(names, first_labels),
                            "b": label_split(names, second_labels),
                        },
                    ).load(retrieve=False)
                    self.assertEqual(
                        list(loaded["target"]), first_labels + second_labels
                    )
                    self.assertEqual(loaded.features["target"].names, names)

    def test_empty_or_null_only_splits_cannot_change_the_label_contract(self):
        cases: list[list[int | None]] = [[], [None]]
        for targets in cases:
            with self.subTest(targets=targets), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(
                    tmp,
                    {
                        "a": label_split(["negative", "positive"], [0]),
                        "b": label_split(["positive", "negative"], targets),
                    },
                )
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)


if __name__ == "__main__":
    unittest.main()
