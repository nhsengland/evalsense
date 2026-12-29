# :material-pipe: Workflow

See [Reading the outcome of a run](../../result-management.md#reading-the-outcome-of-a-run)
for pipeline return values and Web UI status messages.

## Preserved project logs

Opening an existing `Project` preserves untracked generation and evaluation
logs. Use `Project.get_untracked_log_paths` for read-only path discovery.
`Project.get_incomplete_logs` parses those files and can raise on unreadable
content. `Project.cleanup_incomplete_logs` is an explicit operation that removes
only readable, unreferenced error or cancelled logs.

See [Untracked logs](../../result-management.md#untracked-logs) for reference
protection, recovery considerations and the cleanup workflow.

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
