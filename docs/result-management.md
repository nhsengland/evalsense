# Result management

## Reading the outcome of a run

The Web UI reports generation and evaluation counts for the run you just
requested. An exception during scoring can be recorded without stopping the
rest of the batch. Check the status above the counts before using the results.

- **Completed successfully** means every requested evaluation has a new or
  reusable result and no requested stage was incomplete.
- **Partially completed** means some scores are available but some work was
  unsuccessful or skipped. Check the affected experiments before comparing
  scores. For a meta-evaluation, check that every required tier is present.
- **Failed** means no requested evaluation completed. If every evaluation
  was cancelled, the Web UI reports cancellation. A generation-only run with
  no requested scores has a separate message.

For example, if two evaluators share a generation and one scorer fails, the
counts show one successful generation, one successful evaluation and one
failed evaluation. A successful generation alone does not count as a score.

```python
summary = pipeline.run()
scores = summary.evaluations
print(scores.succeeded, scores.reused, scores.failed, scores.cancelled, scores.skipped)
if scores.incomplete or summary.generations.incomplete:
    print("Check the project records before using these results.")
```

`Pipeline.run()` returns an `ExecutionSummary`. Its `generations` and
`evaluations` are separate `StageSummary` objects. Calling `generate()` or
`evaluate()` separately returns just that stage's summary. Callers that ignore
the return value can continue to do so.

| Count | Meaning |
| --- | --- |
| `succeeded` | A new result completed successfully. |
| `reused` | An existing successful result was reused. |
| `failed` | An attempt failed or did not produce a valid result. |
| `cancelled` | Inspect reported a cancelled attempt. |
| `skipped` | A requested evaluation could not start, for example because generation failed. |

Each distinct record is counted once per stage. `completed` adds new and
reused successes. `incomplete` adds failures, cancellations and skips. These
counts describe the current invocation, not all the records in the project.
For details, inspect the project records and logs. If an exception propagates
out of the pipeline, the call raises instead of returning a summary.

## Cache identity

Display names are not sufficient cache keys. Generation records now also include
fingerprints of the solver configuration, preprocessing version, and sample field
mapping. Evaluation records include the evaluator parameters and judge model
configuration. Changing an evaluator does not invalidate reusable generations.

## Corpus BLEU results

The built-in corpus BLEU metric records `aggregation="pooled_epochs"` in
its metric parameters. On repeated runs, the evaluation log also names the
`bleu_epochs` reducer. The aggregation policy is part of the evaluation
cache key. Existing generation logs remain reusable.

Older repeated results may reflect only the first epoch. Recreate the BLEU
evaluator and call `pipeline.evaluate()` on the original generations.
Preserve old logs separately when comparing results across versions.
See [Corpus BLEU across repeated generations](api-reference/evaluation/evaluators.md#corpus-bleu-across-repeated-generations)
for the calculation and the direct Inspect example.

## Generation sources

A configuration key can identify several attempts made with the same settings.
Each evaluation result also stores `source_generation`, a `GenerationSource`
containing the resolved generation-log path and a SHA256 digest of the complete
file. This identifies the saved JSON or `.eval` artifact, including its attempt
metadata. Two attempts that produce the same text still have distinct source
paths. Changing the file contents at an existing path also changes its source.

The source reference is saved with successful and failed evaluations and survives
reopening the project. Inspect it without requesting another evaluation.

```python
result = project.get_record(experiment.evaluation_record)
if result is not None and result.source_generation is not None:
    print(result.source_generation.log_location)
    print(result.source_generation.sha256)
```

Source validation streams the complete generation file through SHA256. It avoids
loading the whole file into memory, but reads it again for each cache validation
and before accepting a successful score. Large logs and multiple evaluators add
file-reading work. The digest does not establish whether the model output or
experimental design is correct.

## Untracked logs

Opening an existing project with `Project(name)` reads its metadata and leaves
generation and evaluation logs in place. A run can write a valid log before its
metadata update is interrupted. Such a file remains available after reopening,
even if it is incomplete or unreadable. Opening the project does not register,
move or delete it.

Use the path inventory to inspect untracked files without parsing their contents.

```python
from evalsense.workflow import Project

project = Project("existing-project")
for path in project.get_untracked_log_paths("generation"):
    print(path)
for path in project.get_untracked_log_paths("evaluation"):
    print(path)
```

The inventory returns sorted `Path` objects for JSON and `.eval` files, including
nested generation-attempt directories. It ignores symbolic links and non-files.
It excludes files referenced by either record map, including
`source_generation.log_location`. Aliases identifying the same file are protected
too. Filesystem errors that prevent reference checks also keep candidate files
out of the inventory.

An untracked path does not prove that the log is complete or belongs to a
particular experiment. Inspect a candidate with `inspect_ai.log.read_eval_log`
and verify its task, generation identity and contents before deliberately
registering it through `project.update_record`. Untracked logs stay outside
`get_logs` and recorded result summaries until registered. There is no automatic
selection between competing logs or reconstruction of project metadata.

The compatibility method `project.get_incomplete_logs(type)` reads the untracked
files and returns their `EvalLog` objects. Its name does not imply a failed or
unfinished status: successful logs can appear too. It raises if a file cannot be
read. Use `get_untracked_log_paths` when working with partial or corrupt files.

### Explicit cleanup

`project.cleanup_incomplete_logs()` is a destructive, explicit operation.
It reads each candidate completely before deciding whether to remove it.

| File condition | Cleanup behaviour |
| --- | --- |
| Untracked, readable `error` or `cancelled` log | Delete the file. |
| `success` or `started` log | Preserve the file. |
| Malformed or unreadable log | Preserve it and log a warning. |
| Direct record reference or generation-source reference | Preserve the file, regardless of status. |
| Reference identity cannot be verified | Preserve candidate files. |
| Symbolic link, directory or unsupported file format | Leave it untouched. |

Failed and cancelled logs can still contain useful partial samples. Inspect and
back up any evidence you need before cleanup. Stop all project writers, reopen
the project to load its latest metadata, and inspect its untracked paths before
making an explicit cleanup call.

```python
# After stopping writers and reviewing the files:
project = Project("existing-project")
project.cleanup_incomplete_logs()
```

Cleanup does not rewrite metadata, register recovered runs or remove attempt
directories. It reloads metadata under the project lock and rechecks references
before deleting each file. External file edits and Inspect log writes can still
change a file during cleanup. See [Concurrent project access](#concurrent-project-access).

## Rerunning experiments

Choose the operation that matches the intended work.

| Operation | Behaviour |
| --- | --- |
| `pipeline.run(force_rerun=True)` | Generate new outputs and evaluate that new generation. |
| `pipeline.evaluate(force_rerun=True)` | Rescore the current successful generation without running generation again. |
| `pipeline.evaluate()` | Reuse a successful evaluation only when its source still matches the current generation. Otherwise initialise from the current generation and score it. |

Generation and evaluation can also run separately. The later evaluation refreshes
its source even without a second force flag.

```python
pipeline.generate(force_rerun=True)
pipeline.evaluate()
```

When a successful replacement generation is recorded, dependent successful
evaluations with an older or missing source become `started`. They are excluded
from `project.get_logs(type="evaluation", status="success")` until rescored. Their
previous evaluation log and source remain accessible until the record is
replaced. The project keeps one current record per configuration and does not
provide an append-only history. Back up original results separately when they
must be retained.

Before recording scoring success, the pipeline checks the generation source
again. If it has been removed or changed, the evaluation is recorded as an error.
The metadata commit also checks the source while holding the project lock. A
change between those checks raises `ProjectConflictError` and leaves the latest
registration intact. Inspect the current records before rerunning evaluation.
Retention of earlier generation artifacts after a failed rerun remains tracked
in [#62](https://github.com/nhsengland/evalsense/issues/62).

## Concurrent project access

Separate `Project` instances can register different generation or evaluation
keys without erasing each other's updates. Each metadata transaction acquires
the project's file lock, reloads `metadata.json`, applies its changes and replaces
the file atomically. The complete replacement is written and flushed before
publication. A failed write leaves the previous metadata and its referenced
logs intact. Superseded logs are removed only after a successful commit and only
when no current direct or generation-source reference protects them. A deletion
failure is reported as a warning; the committed registration remains valid.

Record removal, missing-log pruning and evaluation initialisation use the same
transaction. Initialising an evaluation may refresh its generation copy;
an existing destination is preserved until the replacement metadata is committed.
Creating, resetting and removing a project also use its lock. Lock files live in
`.project-locks` alongside the project directories and remain after project
removal so later operations use the same lock. EvalSense requires
`filelock>=3.30.0` and requests
[persistent native lock files](https://py-filelock.readthedocs.io/en/stable/how-to.html#keep-the-lock-file-on-release).
Storage without native file-lock support is rejected. Do not delete lock files
while project operations may be running. The file-lock wait has a 30-second
timeout and raises `filelock.Timeout`.

### Handling conflicting records

An update or removal raises `ProjectConflictError` if another operation changed
the same key since this instance last observed it. Identical result values still
count as separate updates. Deletion revisions are retained, so deleting and
recreating a record cannot hide a conflict.

`get_record(key)` reads and acknowledges the current revision of that key.
Reading or changing another key does not acknowledge this one. After a conflict,
inspect the latest result and decide whether replacement or a fresh run is
appropriate. Do not retry automatically with an older computed result.

```python
from evalsense.workflow import ProjectConflictError

try:
    project.update_record(record_key, result)
except ProjectConflictError:
    current = project.get_record(record_key)
    print("The saved result changed:", current)
    # Decide whether a new run or a deliberate replacement is appropriate.
```

`update_record()` returns the committed revision. Code that performs longer work
can retain this integer and pass it as `expected_revision` on its completion
update. That expectation remains fixed even if the instance reads the key again.
The pipeline uses this mechanism for generation and scoring, including failures
and retries, and validates the generation source again when committing a
successful evaluation.

`project.records` is the instance's last loaded snapshot. `get_logs()` refreshes
that snapshot without acknowledging each record for replacement. Modify records
through `update_record()` and `remove_record()`; editing the dictionaries and
calling the private `_save()` method is unsupported.

### Project lifetime and storage

New projects have an identity that changes on reset or recreation. An instance
from the previous project cannot write into or remove its replacement. Reopen
the project after a reset. Whole-project removal also refuses an instance that
has not observed newer committed metadata.

Older metadata remains readable without a metadata rewrite. Missing revision
fields are introduced on the next successful update; existing records are
preserved. All concurrent writers must use an EvalSense version with this
transaction support. Older writers can discard the new fields and do not
participate in locking.

Use storage that supports file locking and atomic replacement within a directory.
The transaction covers metadata and coordinated project log removal. Model calls
and Inspect log writes take place outside it. Run at most one active operation
for a given experiment key: a rejected metadata update cannot undo competing
writes to the same log file. Stop generation and scoring before deliberate log
cleanup. The lock does not coordinate external file edits or provide a distributed
transaction across machines, object stores or model services.

## Versioning custom code

Inspect-decorated built-in solvers and scorers supply construction parameters.
The built-in EvalSense evaluator factories declare their metric options explicitly.
For custom code, supply a non-empty `version` and change it when the implementation,
closure state, external files, or other undeclared inputs change. EvalSense does
not attempt to infer arbitrary Python behavior from source code or object reprs.

```python
steps = GenerationSteps("custom generation", custom_solver, version="2")
preprocessor = TaskPreprocessor("normalise", preprocess, version="3")
task = TaskConfig(
    dataset_manager=manager,
    generation_steps=steps,
    task_preprocessor=preprocessor,
    field_spec=record_to_sample,
    field_spec_version="1",
)
evaluator = Evaluator("custom score", custom_scorer, version="4")
```

A custom scorer can additionally declare `cache_parameters` for its configurable
settings. QAGS prompt implementations are custom code, so pass `version` to
`get_qags_evaluator`. Custom metric functions likewise require the containing
evaluator's version. Missing versions for opaque components raise
`CacheIdentityError` instead of silently reusing a name-only identity.

Versions remain the caller's responsibility for external dependencies, including
prompt files and mutable dataset/model revisions. Changes to runtime options
passed directly through `eval_kwargs`, `eval_retry_kwargs`, or `score_kwargs` are
not inferred from a component's construction parameters; update the appropriate
component version when using those options to change experimental conditions.
This change does not provide full environment or arbitrary-code fingerprinting.

## Package and execution settings

Fingerprints include the exact EvalSense and Inspect package versions. Updating
one of these packages creates new cache identities, even when the configuration
is otherwise unchanged. This is conservative: a version number alone does not
establish that two implementations produce equivalent results. Other dependencies
and external inputs still require the explicit versioning described above.

BERTScore's `verbose` setting does not affect its cache identity. When `idf=False`,
`nthreads` is also excluded because no IDF preparation is performed. Both options
are still passed to the calculator.

BERTScore's `device` and `batch_size` remain part of its identity. PyTorch does not
[guarantee bitwise-identical results across devices and batch shapes](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html).
This policy does not treat those execution settings as interchangeable.

## Preprocessed data

Preprocessed JSON files are keyed by the dataset record, Hugging Face dataset-state
fingerprint, and preprocessing identity, including the task-data transport policy.
Mapping from JSON records to Inspect samples happens afterwards; changes to that
mapping invalidate generation while the intermediate JSON remains reusable.

The dataset fingerprint comes from Hugging Face's
[documented cache mechanism](https://huggingface.co/docs/datasets/v3.4.1/about_cache#fingerprint).
Access is isolated in one helper. Missing, blank or non-string fingerprints raise
`CacheIdentityError` before reading or writing a task cache; there is no name-only
fallback. A change to the transport policy creates a new task-cache path even
when the dataset fingerprint is unchanged.

## Numerical task data

Task preprocessing writes JSONL from the stored Arrow values, preserving finite
floating-point values and integers without pandas decimal-precision rounding.
This applies to reference fields, nested metadata and records passed to a custom
`RecordToSample` mapper. Inspect still converts numeric targets to strings; their
numeric value is preserved. Precision already lost during dataset construction
or an explicit preprocessing step cannot be recovered by this transport.

Supported values are strings, booleans, integers, finite floats, `None`, lists or
tuples of supported values and dictionaries with string keys and supported values.
Lists and tuples are written as JSON arrays. Binary16 and binary32 values retain
their stored precision when promoted to Python floats. NaN,
infinities, decimals, timestamps, bytes and other unsupported types raise an
error identifying the row and field. They are never silently replaced with nulls
or rounded values. Convert them deliberately in the preprocessing function, for
example by choosing a string representation for a decimal or timestamp. The
`RecordToSample` mapper runs after serialisation, so such conversions must happen
before it.

The writer reads stored values independently of Hugging Face display formats and
lazy transforms, matching the previous export behaviour. Materialise intended
changes in the preprocessing function, for example with `Dataset.map`, and bump
its explicit `version` when the transformation changes. Use JSON-compatible
columns for custom feature types; a display formatter alone does not change the
stored records.

A task cache is replaced only after every record has been written successfully.
If writing fails, a new partial cache is removed and an existing cache remains
unchanged, including during `force_reprocess=True`.

### Worked example

These references remain nonzero through `FieldSpec`. The same preserved numbers
reach a custom mapper before it creates its Inspect samples.

```python
from math import isclose
from tempfile import TemporaryDirectory

from datasets import Dataset
from inspect_ai.dataset import FieldSpec

from evalsense.datasets.managers.huggingface import HuggingFaceDatasetManager
from evalsense.tasks import DefaultTaskPreprocessor

references = [1e-11, 2e-11, 4e-11]
source = Dataset.from_dict(
    {
        "prompt": ["Return the reference."] * len(references),
        "reference": references,
        "metadata": [{"reference": value} for value in references],
    }
)
with TemporaryDirectory() as directory:
    manager = HuggingFaceDatasetManager(
        "numeric-example", version="v1", splits=["test"], data_dir=directory
    )
    samples = DefaultTaskPreprocessor()(
        source, manager, FieldSpec(input="prompt", target="reference")
    )
    loaded = [float(sample.target) for sample in samples]
    assert loaded == references
    assert [sample.metadata["reference"] for sample in samples] == references

    def accuracy(predictions):
        return sum(
            isclose(prediction, target, rel_tol=1e-6, abs_tol=0.0)
            for prediction, target in zip(predictions, loaded, strict=True)
        ) / len(loaded)

    assert accuracy(references) == 1.0
    assert accuracy([0.0, 0.0, 0.0]) == 0.0
```

### Moving from rounded task caches

The `evalsense.task-jsonl.v1` transport policy is included in the preprocessor's
cache identity. Updated experiments use new task-data, generation and evaluation
identities, including experiments containing only text. This conservative change
prevents reuse of outputs and scores created from potentially rounded references.

Existing JSONL files, project records and logs remain available for inspection.
They are not repaired in place. Rerun affected experiments with the updated code
and original source data to produce new results; compare the records using their
full identities rather than their display names alone.

## Existing projects

Legacy project records and logs remain readable, but old name-only cache entries are not reused by newly configured experiments. Keep a
backup before using a project with older EvalSense releases, which do not know
about these identity fields.

Older evaluation metadata can lack `source_generation`. Loading or reading those
records leaves them available without repairing their reported scores. When
evaluation is requested, a missing or different source causes a fresh copy of
the current successful generation to be scored. Its saved source can then be
reused on subsequent calls. Recheck earlier reports explicitly before relying
on them as measurements of the current generation.

## Rechecking earlier meta-evaluation rankings

Earlier versions of the Meta-Evaluation notebook used the analyser default, which treated higher tier IDs as better quality. If you used those results to choose an evaluator, reopen the original project and recompute the correlations from its saved evaluation logs. This example uses the three tiers from the supplied notebook and assumes higher evaluator scores mean better quality.

```python
from evalsense.workflow import Project
from evalsense.workflow.analysers import MetaResultAnalyser

project = Project("ACI-Bench Perturbation")
results = MetaResultAnalyser()(
    project,
    expected_tiers=[0, 1, 2],
    lower_tier_is_better=True,
)
print(results.select("evaluator", "metric_name", "avg_correlation", "n_included"))
```

Use the original project name, storage location and planned tier IDs for your study. The analysis reads existing scores without running generation or scoring again. Before revising a comparison, check `n_excluded`, `failed_logs`, `unavailable_logs` and `ci_status` in the full result. Changes in which samples qualified can also affect the new ranking.
