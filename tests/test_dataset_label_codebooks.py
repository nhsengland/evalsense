"""Real split codebooks must agree before categorical casts."""

import tempfile
import unittest

from datasets import ClassLabel, Dataset, Features, Value

from dataset_label_fixture import label_split, write_splits


class DatasetLabelCodebookTests(unittest.TestCase):
    def test_independently_encoded_class_subsets_are_rejected(self):
        first = Dataset.from_dict(
            {
                "id": ["a0", "a1"],
                "input": ["negative", "positive"],
                "target": ["negative", "positive"],
            }
        ).class_encode_column("target")
        second = Dataset.from_dict(
            {"id": ["b0"], "input": ["positive"], "target": ["positive"]}
        ).class_encode_column("target")
        self.assertEqual(first.features["target"].names, ["negative", "positive"])
        self.assertEqual(second.features["target"].names, ["positive"])
        self.assertEqual(list(second["target"]), [0])
        for a, b in ((first, second), (second, first)):
            with self.subTest(first=a.features), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(tmp, {"a": a, "b": b})
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)

    def test_multiclass_permutations_do_not_reinterpret_integer_codes(self):
        names = ["negative", "neutral", "positive"]
        for reordered in (
            ["positive", "negative", "neutral"],
            ["negative", "positive", "neutral"],
        ):
            with self.subTest(names=reordered), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(
                    tmp,
                    {
                        "a": label_split(names, [0, 1, 2]),
                        "b": label_split(reordered, [0, 1, 2]),
                    },
                )
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)

    def test_class_names_are_compared_exactly(self):
        for names in (
            ["negative", "different"],
            ["negative", "Positive"],
            ["negative", "positive "],
            ["negative", "positivé"],
        ):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(
                    tmp,
                    {
                        "a": label_split(["negative", "positive"], [0]),
                        "b": label_split(names, [0]),
                    },
                )
                # Even the observed code is shared; the declared mapping differs.
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False)

    def test_missing_categorical_columns_are_rejected_in_both_orders(self):
        labelled = label_split(["negative", "positive"], [0])
        missing = labelled.remove_columns("target")
        for a, b in ((labelled, missing), (missing, labelled)):
            with self.subTest(first=a.features), tempfile.TemporaryDirectory() as tmp:
                manager = write_splits(tmp, {"a": a, "b": b})
                with self.assertRaises(ValueError) as caught:
                    manager.load(retrieve=False)
                self.assertIn("ClassLabel", str(caught.exception))
                self.assertIn("['target']", str(caught.exception))

    def test_string_and_null_features_do_not_acquire_an_implicit_codebook(self):
        labelled = label_split(["negative", "positive"], [0])
        for dtype, values in (("string", ["negative"]), ("null", [None])):
            plain = Dataset.from_dict(
                {"id": ["0"], "input": ["negative"], "target": values},
                features=Features(
                    {
                        "id": Value("string"),
                        "input": Value("string"),
                        "target": Value(dtype),
                    }
                ),
            )
            for a, b in ((labelled, plain), (plain, labelled)):
                with (
                    self.subTest(dtype=dtype, first=a.features),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    manager = write_splits(tmp, {"a": a, "b": b})
                    with self.assertRaises(ValueError):
                        manager.load(retrieve=False)

    def test_generated_numeric_class_names_match_identical_explicit_names(self):
        generated = Dataset.from_dict(
            {"target": [0, 1]},
            features=Features({"target": ClassLabel(num_classes=2)}),
        )
        explicit = Dataset.from_dict(
            {"target": [1, 0]},
            features=Features({"target": ClassLabel(names=["0", "1"])}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(tmp, {"a": generated, "b": explicit}).load(
                retrieve=False
            )
            self.assertEqual(
                loaded.features["target"].int2str(list(loaded["target"])),
                ["0", "1", "1", "0"],
            )


if __name__ == "__main__":
    unittest.main()
