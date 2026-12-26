"""Small local datasets for categorical split regression tests."""

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

from evalsense.datasets.managers.huggingface import HuggingFaceDatasetManager


def label_split(
    names: list[str],
    targets: list[int | None],
    *,
    ids: list[str] | None = None,
    predictions: list[str] | None = None,
    label_id: str | None = None,
) -> Dataset:
    label = ClassLabel(names=names, id=label_id)
    return Dataset.from_dict(
        {
            "id": ids if ids is not None else [str(i) for i in range(len(targets))],
            "input": predictions
            if predictions is not None
            else [
                label.int2str(value) if value is not None and value >= 0 else "unknown"
                for value in targets
            ],
            "target": targets,
        },
        features=Features(
            {"id": Value("string"), "input": Value("string"), "target": label}
        ),
    )


def write_splits(
    directory: str,
    splits: dict[str, Dataset],
    selected: list[str] | None = None,
) -> HuggingFaceDatasetManager:
    manager = HuggingFaceDatasetManager(
        "categorical-fixture",
        version="v1",
        splits=list(splits) if selected is None else selected,
        data_dir=directory,
    )
    DatasetDict(splits.items()).save_to_disk(
        manager.main_data_path, num_shards={name: 1 for name in splits}
    )
    return manager
