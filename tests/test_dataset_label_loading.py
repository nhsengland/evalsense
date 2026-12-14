"""Split selection, dictionary loading and caches retain label meaning."""

import hashlib
import tempfile
import unittest
from unittest.mock import patch

from datasets import DatasetDict

from dataset_label_fixture import label_split, write_splits


def source_hashes(manager):
    return {
        str(path.relative_to(manager.main_data_path)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in manager.main_data_path.rglob("*")
        if path.is_file()
    }


class DatasetLabelLoadingTests(unittest.TestCase):
    def test_dictionary_mode_retains_original_split_mappings_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(["negative", "positive"], [0, 1]),
                    "b": label_split(["positive", "negative"], [1, 0]),
                },
            )
            separate = manager.load(retrieve=False, load_as_dict=True)
            self.assertEqual(
                separate["a"].features["target"].names, ["negative", "positive"]
            )
            self.assertEqual(
                separate["b"].features["target"].names, ["positive", "negative"]
            )
            for split in separate.values():
                self.assertEqual(
                    split.features["target"].int2str(list(split["target"])),
                    ["negative", "positive"],
                )
            self.assertIs(manager.dataset_dict, separate)
            self.assertIsNone(manager.dataset)
            with self.assertRaises(ValueError):
                manager.load(retrieve=False)
            self.assertIs(manager.load(retrieve=False, load_as_dict=True), separate)
            self.assertIsNone(manager.dataset)
            manager.unload()
            self.assertIsNone(manager.dataset_dict)
            self.assertIsNone(manager.dataset)

    def test_single_selected_split_preserves_its_own_codebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(["negative", "positive"], [0]),
                    "b": label_split(["positive", "negative"], [0]),
                },
                selected=["b"],
            )
            loaded = manager.load(retrieve=False)
            self.assertEqual(loaded.features["target"].names, ["positive", "negative"])
            self.assertEqual(
                loaded.features["target"].int2str(list(loaded["target"])), ["positive"]
            )

    def test_unselected_incompatible_split_does_not_block_compatible_splits(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [0], ids=["a0"]),
                    "b": label_split(names, [1], ids=["b0"]),
                    "c": label_split(list(reversed(names)), [0], ids=["c0"]),
                },
                selected=["b", "a"],
            )
            loaded = manager.load(retrieve=False)
            self.assertEqual(list(loaded["id"]), ["a0", "b0"])
            self.assertEqual(
                loaded.features["target"].int2str(list(loaded["target"])), names
            )

    def test_uncached_dictionary_load_still_preserves_mappings(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(["negative", "positive"], [0]),
                    "b": label_split(["positive", "negative"], [0]),
                },
            )
            separate = manager.load(retrieve=False, cache=False, load_as_dict=True)
            self.assertIsNone(manager.dataset_dict)
            self.assertIsNone(manager.dataset)
            self.assertEqual(separate["a"].features["target"].int2str(0), "negative")
            self.assertEqual(separate["b"].features["target"].int2str(0), "positive")

    def test_rejected_load_leaves_saved_source_files_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(["negative", "positive"], [0]),
                    "b": label_split(["positive", "negative"], [0]),
                },
            )
            before = source_hashes(manager)
            with self.assertRaises(ValueError):
                manager.load(retrieve=False, cache=False)
            self.assertEqual(source_hashes(manager), before)
            self.assertIsNone(manager.dataset)

    def test_failed_load_does_not_poison_a_later_valid_load(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp,
                {
                    "a": label_split(names, [0]),
                    "b": label_split(list(reversed(names)), [0]),
                },
            )
            with self.assertRaises(ValueError):
                manager.load(retrieve=False)
            repaired = DatasetDict(
                {"a": label_split(names, [0]), "b": label_split(names, [1])}
            )
            with patch(
                "evalsense.datasets.dataset_manager.load_from_disk",
                return_value=repaired,
            ):
                loaded = manager.load(retrieve=False)
            self.assertIs(manager.dataset, loaded)
            self.assertEqual(
                loaded.features["target"].int2str(list(loaded["target"])), names
            )

    def test_forced_retrieval_revalidates_a_previously_cached_dataset(self):
        names = ["negative", "positive"]
        with tempfile.TemporaryDirectory() as tmp:
            manager = write_splits(
                tmp, {"a": label_split(names, [0]), "b": label_split(names, [1])}
            )
            manager.load(retrieve=False)
            incompatible = DatasetDict(
                {
                    "a": label_split(names, [0]),
                    "b": label_split(list(reversed(names)), [0]),
                }
            )
            with (
                patch.object(manager, "retrieve") as retrieve,
                patch(
                    "evalsense.datasets.dataset_manager.load_from_disk",
                    return_value=incompatible,
                ),
            ):
                with self.assertRaises(ValueError):
                    manager.load(retrieve=False, force_retrieve=True)
                retrieve.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
