# Categorical dataset splits

A Hugging Face `ClassLabel` stores integers with an ordered list of class names.
The names give those integers their meaning. For example, code `0` means
`negative` in `["negative", "positive"]`, but means `positive` in
`["positive", "negative"]`.

## Loading a combined dataset

`DatasetManager.load()` checks categorical definitions across the selected splits
before casting or concatenating any split. Every categorical field must have the
same ordered class names in every selected split. This includes nested records,
lists and sequences, and categorical columns used as metadata.

| Selected split definitions | Combined loading |
| --- | --- |
| Identical class names in the same order | Allowed |
| The same names in a different order | Raises `ValueError` |
| A split declares only a subset of the classes | Raises `ValueError` |
| A categorical field is missing or has a plain integer, string or null type | Raises `ValueError` |

The error identifies the incompatible splits and the feature path, such as
`['annotation']['label']` or `['labels'][]`. Class names are compared exactly,
including case and whitespace. Differences in optional `ClassLabel.id` metadata
are allowed.

The check uses the declared schemas, including empty and null-only splits.
Unselected splits do not affect compatibility. Loading one selected split retains
that split's own mapping. Compatible null values and negative unknown-label codes
remain unchanged; your task must decide how to handle them.

The existing casts for noncategorical columns still apply. This check does not
make otherwise incompatible physical schemas compatible.

## Keeping split-specific mappings

Use dictionary loading when the splits need separate interpretation:

```python
splits = dataset_manager.load(retrieve=False, load_as_dict=True)

for split_name, split in splits.items():
    label = split.features["target"]
    decoded = [
        label.int2str(value)
        if value is not None and value >= 0
        else None
        for value in split["target"]
    ]
```

Each returned split retains its original feature definitions and stored values.
Dictionary loading does not change the requirements for a later combined load.

## Explicitly aligning class names

If the different mappings intentionally describe the same classes, choose a
canonical mapping and remap each value through its source class name. Changing
feature metadata alone does not perform this remapping.

This example aligns a scalar `target` field. It retains other columns and passes
through null and unknown-label values:

```python
from datasets import ClassLabel, Features, concatenate_datasets

splits = dataset_manager.load(retrieve=False, load_as_dict=True)
canonical = ClassLabel(names=["negative", "positive"])
canonical_codes = {name: index for index, name in enumerate(canonical.names)}


def align_target(split):
    source = split.features["target"]
    if not isinstance(source, ClassLabel):
        raise ValueError("The target must declare its source ClassLabel mapping")

    def remap(row):
        value = row["target"]
        if value is None or value < 0:
            return {"target": value}
        name = source.int2str(value)
        if name not in canonical_codes:
            raise ValueError(f"Source class {name!r} is absent from the canonical mapping")
        return {"target": canonical_codes[name]}

    return split.map(
        remap,
        features=Features({**split.features, "target": canonical}),
    )


aligned = [align_target(split) for split in splits.values()]
combined = concatenate_datasets(aligned)
```

The canonical mapping must include every valid source class that you intend to
retain. Name matching is exact; an unknown class name raises an error. Nested categorical fields need
corresponding explicit transformations. Check the decoded class names before and
after transformation, then persist corrected source data under a new dataset
version if it will be reused.

EvalSense's default task preprocessor transports the stored values. It does not
automatically decode categorical integers to class names. If a scorer expects
names, decode using the validated feature definition in a task preprocessor or
sample mapper.

## Existing evaluation results

The loader does not rewrite existing task files or result logs. If earlier runs
used incompatible mappings, preserve those results as historical records,
correct the source data and rerun under a new dataset version or in a fresh
project. Keep the original and corrected results distinguishable.

For the Hugging Face feature APIs, see the
[ClassLabel reference](https://huggingface.co/docs/datasets/v4.8.4/en/package_reference/main_classes#datasets.ClassLabel).
