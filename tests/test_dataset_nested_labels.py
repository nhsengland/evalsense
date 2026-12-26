"""Categorical meanings stay intact in nested dataset records."""

import tempfile
import unittest

from datasets import ClassLabel, Dataset, Features, Value

from dataset_label_fixture import write_splits


def nested_split(names, labels):
    return Dataset.from_dict(
        {
            "record": [
                {"annotation": {"label": label, "note": "reviewed"}} for label in labels
            ]
        },
        features=Features(
            {
                "record": {
                    "annotation": {
                        "label": ClassLabel(names=names),
                        "note": Value("string"),
                    }
                }
            }
        ),
    )


class NestedDatasetLabelTests(unittest.TestCase):
    def test_matching_nested_labels_preserve_decoded_references(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": nested_split(names, [1, 0]),
                    "b": nested_split(names, [0, 1]),
                },
            )
            loaded = manager.load(retrieve=False)
            feature = loaded.features["record"]["annotation"]["label"]
            self.assertEqual(
                [
                    feature.int2str(record["annotation"]["label"])
                    for record in loaded["record"]
                ],
                ["positive", "negative", "negative", "positive"],
            )

    def test_reversed_deep_label_mapping_reports_the_field_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": nested_split(["negative", "positive"], [0]),
                    "b": nested_split(["positive", "negative"], [0]),
                },
            )
            with self.assertRaises(ValueError) as raised:
                manager.load(retrieve=False)
            for part in ("a", "b", "record", "annotation", "label"):
                self.assertIn(part, str(raised.exception))

    def test_all_categorical_columns_are_checked(self):
        def split(quality_names):
            return Dataset.from_dict(
                {"target": [1], "review": [{"quality": 0}]},
                features=Features(
                    {
                        "target": ClassLabel(names=["negative", "positive"]),
                        "review": {"quality": ClassLabel(names=quality_names)},
                    }
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": split(["approved", "rejected"]),
                    "b": split(["rejected", "approved"]),
                },
            )
            with self.assertRaises(ValueError) as raised:
                manager.load(retrieve=False)
            self.assertIn("quality", str(raised.exception))

    def test_nested_labels_cannot_gain_or_lose_a_codebook(self):
        def split(feature):
            return Dataset.from_dict(
                {"record": [{"label": 0}]},
                features=Features({"record": {"label": feature}}),
            )

        categorical = split(ClassLabel(names=["negative", "positive"]))
        numeric = split(Value("int64"))
        for left, right in ((categorical, numeric), (numeric, categorical)):
            with self.subTest(left=left.features), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(tmp, {"a": left, "b": right})
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)

    def test_dotted_column_name_does_not_hide_a_nested_label_conflict(self):
        def split(names):
            return Dataset.from_dict(
                {"record": [{"label": 0}], "record.label": [0]},
                features=Features(
                    {
                        "record": {"label": ClassLabel(names=names)},
                        "record.label": ClassLabel(names=["fixed", "other"]),
                    }
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": split(["negative", "positive"]),
                    "b": split(["positive", "negative"]),
                },
            )
            with self.assertRaises(ValueError):
                manager.load(retrieve=False)

    def test_nested_field_order_does_not_change_label_compatibility(self):
        left = Dataset.from_dict(
            {"record": [{"label": 1, "value": 7}]},
            features=Features(
                {
                    "record": {
                        "label": ClassLabel(names=["negative", "positive"]),
                        "value": Value("int64"),
                    }
                }
            ),
        )
        right = Dataset.from_dict(
            {"record": [{"value": 8, "label": 0}]},
            features=Features(
                {
                    "record": {
                        "value": Value("int64"),
                        "label": ClassLabel(names=["negative", "positive"]),
                    }
                }
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(tmp, {"a": left, "b": right}).load(retrieve=False)
            self.assertEqual(
                list(loaded["record"]),
                [{"label": 1, "value": 7}, {"label": 0, "value": 8}],
            )


if __name__ == "__main__":
    unittest.main()
