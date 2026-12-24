# :material-pipe: Workflow

## Preserved project logs

Opening an existing `Project` preserves untracked generation and evaluation
logs. Use `Project.get_untracked_log_paths` for read-only path discovery.
`Project.get_incomplete_logs` parses those files and can raise on unreadable
content. `Project.cleanup_incomplete_logs` is an explicit operation that removes
only readable, unreferenced error or cancelled logs.

See [Untracked logs](../../result-management.md#untracked-logs) for reference
protection, recovery considerations and the cleanup workflow.

::: evalsense.workflow
