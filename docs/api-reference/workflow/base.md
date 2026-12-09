# :material-pipe: Workflow

## Project transactions

Project record mutations reload current metadata under a shared file lock and
publish complete metadata atomically. Unrelated keys are preserved. Conflicting
changes to a key raise `ProjectConflictError`; inspect it with
`Project.get_record()` before deciding whether to retry.

`Project.update_record()` returns its committed revision and accepts
`expected_revision` for work that must keep its original expectation. Project
reset or recreation requires a new instance. Direct dictionary edits and private
`_save()` calls are unsupported.

See [Concurrent project access](../../result-management.md#concurrent-project-access)
for conflict handling, legacy files, lock timeouts and log-writing limits.

::: evalsense.workflow
