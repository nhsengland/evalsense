"""Class-label validation follows the stored structure of list features."""

import tempfile
import unittest

from datasets import ClassLabel, Dataset, Features, LargeList, Sequence, Value

from dataset_label_fixture import write_splits


def list_split(feature, values):
    return Dataset.from_dict({"labels": values}, features=Features({"labels": feature}))


class DatasetLabelSequenceTests(unittest.TestCase):
    def test_matching_sequence_and_large_list_labels_preserve_meaning(self):
        for container in (Sequence, LargeList, lambda feature: [feature]):
            with (
                self.subTest(container=container),
                tempfile.TemporaryDirectory() as tmp,
            ):
                feature = container(ClassLabel(names=["negative", "positive"]))
                loaded = write_splits(
                    tmp,
                    {
                        "a": list_split(feature, [[1, 0], []]),
                        "b": list_split(feature, [[0, 1]]),
                    },
                ).load(retrieve=False)
                label = loaded.features["labels"]
                label = label[0] if isinstance(label, list) else label.feature
                self.assertEqual(
                    [
                        [label.int2str(value) for value in row]
                        for row in loaded["labels"]
                    ],
                    [["positive", "negative"], [], ["negative", "positive"]],
                )

    def test_reversed_mappings_are_rejected_in_each_list_container(self):
        for container in (Sequence, LargeList, lambda feature: [feature]):
            with (
                self.subTest(container=container),
                tempfile.TemporaryDirectory() as tmp,
            ):
                manager = write_splits(
                    tmp,
                    {
                        "a": list_split(
                            container(ClassLabel(names=["negative", "positive"])),
                            [[0, 1]],
                        ),
                        "b": list_split(
                            container(ClassLabel(names=["positive", "negative"])),
                            [[0, 1]],
                        ),
                    },
                )
                with self.assertRaises(ValueError) as raised:
                    manager.load(retrieve=False)
                self.assertIn("labels", str(raised.exception))

    def test_fixed_length_sequences_keep_their_categorical_mapping(self):
        feature = Sequence(ClassLabel(names=["negative", "positive"]), length=2)
        with tempfile.TemporaryDirectory() as tmp:
            loaded = write_splits(
                tmp,
                {
                    "a": list_split(feature, [[0, 1]]),
                    "b": list_split(feature, [[1, 0]]),
                },
            ).load(retrieve=False)
            self.assertEqual(list(loaded["labels"]), [[0, 1], [1, 0]])
            self.assertEqual(loaded.features["labels"].length, 2)
            self.assertEqual(
                loaded.features["labels"].feature.names, ["negative", "positive"]
            )

    def test_nested_sequences_cannot_hide_reversed_mappings(self):
        def split(names):
            return list_split(Sequence(Sequence(ClassLabel(names=names))), [[[0], [1]]])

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

    def test_sequence_of_records_checks_each_label_mapping(self):
        def split(names, *, sequence_dict):
            fields = {"label": ClassLabel(names=names), "note": Value("string")}
            feature = Sequence(fields) if sequence_dict else [fields]
            values = (
                [{"label": [0, 1], "note": ["one", "two"]}]
                if sequence_dict
                else [[{"label": 0, "note": "one"}, {"label": 1, "note": "two"}]]
            )
            return list_split(feature, values)

        for sequence_dict in (False, True):
            with self.subTest(sequence_dict=sequence_dict):
                with tempfile.TemporaryDirectory() as tmp:
                    manager = write_splits(
                        tmp,
                        {
                            "a": split(
                                ["negative", "positive"], sequence_dict=sequence_dict
                            ),
                            "b": split(
                                ["positive", "negative"], sequence_dict=sequence_dict
                            ),
                        },
                    )
                    with self.assertRaises(ValueError):
                        manager.load(retrieve=False)

    def test_sequence_dict_matches_the_equivalent_dictionary_of_sequences(self):
        fields = {
            "label": ClassLabel(names=["negative", "positive"]),
            "note": Value("string"),
        }
        implicit = list_split(Sequence(fields), [{"label": [0], "note": ["first"]}])
        explicit = list_split(
            {key: Sequence(value) for key, value in fields.items()},
            [{"label": [1], "note": ["second"]}],
        )
        for left, right in ((implicit, explicit), (explicit, implicit)):
            with self.subTest(left=left.features), tempfile.TemporaryDirectory() as tmp:
                loaded = write_splits(tmp, {"a": left, "b": right}).load(retrieve=False)
                self.assertEqual(len(loaded), 2)
                self.assertEqual(
                    list(loaded["labels"]), list(left["labels"]) + list(right["labels"])
                )

    def test_literal_list_suffix_does_not_hide_a_sequence_label_conflict(self):
        def split(names):
            return Dataset.from_dict(
                {"labels": [[0]], "labels[]": [0]},
                features=Features(
                    {
                        "labels": Sequence(ClassLabel(names=names)),
                        "labels[]": ClassLabel(names=["fixed", "other"]),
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


if __name__ == "__main__":
    unittest.main()
