from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Literal, overload
from uuid import uuid4

from filelock import FileLock
from inspect_ai.log import EvalLog, read_eval_log
from pydantic import BaseModel, Field, StrictInt, field_serializer, model_validator

from evalsense.constants import PROJECTS_PATH
from evalsense.evaluation import (
    EvaluationRecord,
    GenerationRecord,
    GenerationSource,
    RecordStatus,
    ResultRecord,
)
from evalsense.logging import get_logger
from evalsense.utils.files import to_safe_filename
from evalsense.utils.cache import fingerprint

logger = get_logger(__name__)


class ProjectConflictError(RuntimeError):
    """A record or project changed since this operation observed it."""


def _record_identity(record_key: GenerationRecord | EvaluationRecord) -> str:
    """Identify a metadata key independently of package versions."""
    if type(record_key) not in (GenerationRecord, EvaluationRecord):
        raise TypeError(f"Invalid record type: {type(record_key)}")
    payload = [
        "evalsense-project-record-v1", type(record_key).__name__,
        record_key.model_dump(mode="json"),
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class ProjectRecords(BaseModel):
    """Metadata for generation and evaluation records associated with a project."""

    project_id: str | None = Field(default=None, min_length=1)
    revision: int = Field(default=0, ge=0, strict=True)
    record_revisions: dict[str, StrictInt] = {}
    generation: dict[GenerationRecord, ResultRecord] = {}
    evaluation: dict[EvaluationRecord, ResultRecord] = {}

    @model_validator(mode="after")
    def validate_revisions(self) -> "ProjectRecords":
        if any(
            value < 1 or value > self.revision
            for value in self.record_revisions.values()
        ):
            raise ValueError("Record revisions must lie within the project revision.")
        return self

    @field_serializer("generation")
    def serialise_generation(
        self,
        value: dict[GenerationRecord, ResultRecord],
    ) -> list[tuple[dict, dict]]:
        """Convert generation records to a serializable format."""
        return [(k.model_dump(), v.model_dump()) for k, v in value.items()]

    @field_serializer("evaluation")
    def serialise_evaluation(
        self,
        value: dict[EvaluationRecord, ResultRecord],
    ) -> list[tuple[dict, dict]]:
        """Converts evaluation records to a serializable format."""
        return [(k.model_dump(), v.model_dump()) for k, v in value.items()]

    @model_validator(mode="before")
    @classmethod
    def transform_lists_to_dicts(cls, values: dict) -> dict:
        """Converts serialized lists back into dictionaries."""
        values["generation"] = {
            GenerationRecord.model_validate(k): ResultRecord.model_validate(v)
            for k, v in values.get("generation", [])
        }
        values["evaluation"] = {
            EvaluationRecord.model_validate(k): ResultRecord.model_validate(v)
            for k, v in values.get("evaluation", [])
        }
        return values


class Project:
    """An EvalSense project, tracking the performed experiments and their results."""

    METADATA_FILE = "metadata.json"

    def __init__(
        self,
        name: str,
        load_existing: bool = True,
        reset_project: bool = False,
    ) -> None:
        """Initializes a project.

        Args:
            name (str): The name of the project.
            load_existing (bool): Whether to load an existing project if it exists.
                Defaults to True.
            reset_project (bool): Whether to reset the project if it exists. Defaults
                to False. If True, the existing project will be deleted and a new one
                will be created.
        """
        PROJECTS_PATH.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._thread_lock = RLock()
        lock_directory = PROJECTS_PATH / ".project-locks"
        lock_directory.mkdir(exist_ok=True)
        # The lock survives project removal and preserves filesystem name aliases.
        self._file_lock = FileLock(
            str(lock_directory / to_safe_filename(name)), timeout=30,
            preserve_lock_file=True,
        )
        self._transaction_depth = 0
        self._changed_keys: set[GenerationRecord | EvaluationRecord] = set()
        self._pending_log_removals: list[ResultRecord] = []
        self._acknowledged: set[GenerationRecord | EvaluationRecord] = set()
        self._next_revision = 0

        with self._thread_lock, self._file_lock:
            if reset_project:
                self.remove()

            project_exists = self.project_path.exists()
            if project_exists and not load_existing:
                raise ValueError(
                    f"Project with name {name} already exists. "
                    "Either choose a different name or set load_existing=True."
                )
            elif project_exists:
                self._load_existing_project()
            else:
                self.records = ProjectRecords(project_id=uuid4().hex)
                self._write_metadata()
                self._remember_loaded_state()

    @property
    def project_path(self) -> Path:
        """Returns the path to the project directory."""
        return PROJECTS_PATH / to_safe_filename(self.name)

    @property
    def generation_log_path(self) -> Path:
        """Returns the path to the generation log directory."""
        return self.project_path / "generation_logs"

    @property
    def evaluation_log_path(self) -> Path:
        """Returns the path to the evaluation log directory."""
        return self.project_path / "evaluation_logs"

    def _read_metadata(self) -> ProjectRecords:
        """Read metadata without inspecting or modifying experiment logs."""
        metadata_file = self.project_path / self.METADATA_FILE
        try:
            return ProjectRecords.model_validate_json(
                metadata_file.read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            raise ValueError(
                f"Attempting to load a non-existent project {self.name}."
            ) from None

    def _load_existing_project(self) -> None:
        """Loads an existing project from disk."""
        self.records = self._read_metadata()
        self._remember_loaded_state()

    def _remember_loaded_state(self) -> None:
        self._project_id = self.records.project_id
        self._last_revision = self.records.revision
        self._observed_revisions = self.records.record_revisions.copy()

    def _check_project(self, records: ProjectRecords) -> None:
        if records.project_id != self._project_id:
            raise ProjectConflictError(
                "The project was reset or recreated. Reopen it before making changes."
            )
        if records.revision < self._last_revision:
            raise ProjectConflictError("Project metadata revisions moved backwards.")

    def _record_revision(self, record_key: GenerationRecord | EvaluationRecord) -> int:
        if record_key in self._changed_keys:
            return self._next_revision
        return self.records.record_revisions.get(_record_identity(record_key), 0)

    def _check_record_revision(
        self, record_key: GenerationRecord | EvaluationRecord,
        expected_revision: int | None = None,
    ) -> None:
        identity = _record_identity(record_key)
        actual = self._record_revision(record_key)
        if expected_revision is None:
            expected_revision = (
                actual if record_key in self._acknowledged
                else self._observed_revisions.get(identity, 0)
            )
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer.")
        if actual != expected_revision:
            raise ProjectConflictError(
                "The record changed in another operation. Read the latest record "
                "before deciding whether to retry."
            )

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Reload and commit one mutation while excluding other project writers."""
        with self._thread_lock, self._file_lock:
            if self._transaction_depth:
                yield
                return
            try:
                latest = self._read_metadata()
            except ValueError:
                if not (self.project_path / self.METADATA_FILE).exists():
                    raise ProjectConflictError(
                        "The project was removed. Reopen it before making changes."
                    ) from None
                raise
            self._check_project(latest)
            self.records = latest
            before = self.records.model_copy(deep=True)
            self._changed_keys = set()
            self._acknowledged = set()
            self._next_revision = before.revision + 1
            self._pending_log_removals = []
            self._transaction_depth = 1
            try:
                yield
                if self._changed_keys:
                    self.records.revision = self._next_revision
                    for key in self._changed_keys:
                        self.records.record_revisions[_record_identity(key)] = (
                            self._next_revision
                        )
                    self._save()
                for key in self._acknowledged | self._changed_keys:
                    identity = _record_identity(key)
                    self._observed_revisions[identity] = (
                        self.records.record_revisions.get(identity, 0)
                    )
                self._last_revision = self.records.revision
            except BaseException:
                self.records = before
                raise
            finally:
                self._transaction_depth = 0
            # A failed metadata publication must never delete a referenced log.
            for record in self._pending_log_removals:
                try:
                    self._remove_log_file(record)
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning(
                        f"Metadata saved, but an obsolete log could not be removed: {exc}"
                    )
            self._pending_log_removals = []

    def _save(self) -> None:
        """Commit only the fresh state held by the current transaction."""
        if not self._transaction_depth:
            raise RuntimeError("Use update_record() or remove_record() to save changes.")
        self._write_metadata()

    def _write_metadata(self) -> None:
        """Saves the project metadata to disk."""
        self.project_path.mkdir(parents=True, exist_ok=True)
        metadata_file = self.project_path / self.METADATA_FILE
        payload = self.records.model_dump_json(indent=4)
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.project_path,
                prefix=".metadata-", suffix=".tmp", delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            temporary_path.replace(metadata_file)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def remove(self) -> None:
        """Removes the project from disk."""
        with self._thread_lock, self._file_lock:
            if self.project_path.exists():
                if hasattr(self, "_project_id"):
                    latest = self._read_metadata()
                    self._check_project(latest)
                    if latest.revision != self._last_revision:
                        raise ProjectConflictError(
                            "The project changed. Reopen it before removing it."
                        )
                shutil.rmtree(self.project_path)

    def _remove_log_file(
        self,
        record: ResultRecord | None,
    ):
        """Removes the log file associated with the record, if it exists.

        Args:
            record (ResultRecord | None): The record associated with the log file.
        """
        if record is None or record.log_location is None:
            return
        log_path = Path(record.log_location)
        if not self._is_referenced_log_path(log_path):
            log_path.unlink(missing_ok=True)

    def update_record(
        self,
        record_key: GenerationRecord | EvaluationRecord,
        record_value: ResultRecord,
        *,
        keep_previous_log: bool = False,
        init_eval_record_from_generations: bool = False,
        expected_revision: int | None = None,
    ) -> int:
        """Updates the generation or evaluation record with the specified result.

        Args:
            record_key (GenerationRecord | EvaluationRecord): The generation
                or evaluation record to update.
            record_value (ResultRecord): The generation or evaluation result.
            keep_previous_log (bool): Keep the previous file when replacing its record.
            init_eval_record_from_generations (bool): Whether to initialise or
                refresh an evaluation from its current successful generation.
                Defaults to False. Applies only to EvaluationRecord keys.
            expected_revision (int | None): Expected revision captured before a
                longer operation. Defaults to this instance's last observation.

        Returns:
            int: The committed revision of the updated record.

        Raises:
            ProjectConflictError: If another operation changed this record.
        """
        with self._transaction():
            self._check_record_revision(record_key, expected_revision)
            current_record = self.get_record(
                record_key,
                init_eval_record_from_generations=init_eval_record_from_generations,
            )
            if (
                type(record_key) is EvaluationRecord
                and record_value.status == "success"
                and record_value.source_generation is not None
                and not self._matches_generation_source(
                    record_key.generation_record, record_value.source_generation
                )
            ):
                raise ProjectConflictError(
                    "Generation source changed during evaluation. Rerun evaluation."
                )
            outdated_evaluations = []
            if type(record_key) is GenerationRecord and record_value.status == "success":
                dependent_evaluations = [
                    (key, result)
                    for key, result in self.records.evaluation.items()
                    if key.generation_record == record_key and result.status == "success"
                ]
                if dependent_evaluations:
                    source = (
                        GenerationSource.capture(record_value.log_location)
                        if record_value.log_location
                        and Path(record_value.log_location).is_file()
                        else None
                    )
                    outdated_evaluations = [
                        (key, result)
                        for key, result in dependent_evaluations
                        if source is None or result.source_generation != source
                    ]
            if type(record_key) is GenerationRecord:
                self.records.generation[record_key] = record_value
                for key, result in outdated_evaluations:
                    self.records.evaluation[key] = result.model_copy(
                        update={"status": "started"}
                    )
            elif type(record_key) is EvaluationRecord:
                self.records.evaluation[record_key] = record_value
            else:
                raise TypeError(f"Invalid record type: {type(record_key)}")
            if (
                not keep_previous_log
                and current_record is not None
                and current_record.log_location is not None
                and current_record.log_location != record_value.log_location
            ):
                self._pending_log_removals.append(current_record)
            self._changed_keys.add(record_key)
            self._changed_keys.update(key for key, _ in outdated_evaluations)
            return self._next_revision

    def remove_record(
        self,
        record_key: GenerationRecord | EvaluationRecord,
    ):
        """Removes the generation or evaluation record.

        Args:
            record_key (GenerationRecord | EvaluationRecord): The generation
                or evaluation record to remove.
        """
        with self._transaction():
            self._check_record_revision(record_key)
            self._acknowledged.add(record_key)
            if type(record_key) is GenerationRecord:
                record = self.records.generation.pop(record_key, None)
            elif type(record_key) is EvaluationRecord:
                record = self.records.evaluation.pop(record_key, None)
            else:
                raise TypeError(f"Invalid record type: {type(record_key)}")

            if record is not None:
                self._pending_log_removals.append(record)
                self._changed_keys.add(record_key)

    def _retrieve_verify_record(self, record_key: GenerationRecord | EvaluationRecord):
        """Retrieves and verifies the generation or evaluation record.

        Args:
            record_key (GenerationRecord | EvaluationRecord): The generation
                or evaluation record to retrieve.

        Returns:
            ResultRecord | None: The generation or evaluation result, or None if
                a valid record does not exist.
        """
        self._acknowledged.add(record_key)
        if type(record_key) is GenerationRecord:
            retrieved_record = self.records.generation.get(record_key, None)
        elif type(record_key) is EvaluationRecord:
            retrieved_record = self.records.evaluation.get(record_key, None)
        else:
            raise TypeError(f"Invalid record type: {type(record_key)}")

        if retrieved_record is not None and retrieved_record.log_location is not None:
            log_path = Path(retrieved_record.log_location)
            if not log_path.exists():
                # Stale record, remove it
                logger.warning(
                    f"⚠️  Log file {log_path} does not exist. Removing stale record."
                )
                self.remove_record(record_key)
                retrieved_record = None
        return retrieved_record

    def get_record(
        self,
        record_key: GenerationRecord | EvaluationRecord,
        *,
        init_eval_record_from_generations: bool = False,
    ) -> ResultRecord | None:
        """Returns the generation or evaluation record for the given key.

        With `init_eval_record_from_generations=True`, ensure the evaluation
        uses the current successful generation. Missing or outdated source
        provenance causes the evaluation to be initialised again.

        Args:
            record_key (GenerationRecord | EvaluationRecord): The generation
                or evaluation record to retrieve.
            init_eval_record_from_generations (bool): Whether to initialise or
                refresh an evaluation from its current successful generation.
                Defaults to False. Applies only to EvaluationRecord keys.

        Returns:
            ResultRecord | None: The generation or evaluation result, or None if
                a valid record does not exist.
        """
        with self._transaction():
            if type(record_key) is GenerationRecord:
                return self._retrieve_verify_record(record_key)
            elif type(record_key) is EvaluationRecord:
                retrieved_eval_record = self._retrieve_verify_record(record_key)
                if not init_eval_record_from_generations:
                    return retrieved_eval_record

                generation_result = self._retrieve_verify_record(
                    record_key.generation_record
                )
                if (
                    generation_result is None
                    or generation_result.status != "success"
                    or generation_result.log_location is None
                ):
                    return None

                source = GenerationSource.capture(generation_result.log_location)
                if retrieved_eval_record is not None and retrieved_eval_record.log_location:
                    # Older projects could store a failed generation as an evaluation.
                    evaluation_path = Path(retrieved_eval_record.log_location)
                    if (
                        retrieved_eval_record.source_generation == source
                        and evaluation_path.resolve().parent == self.evaluation_log_path.resolve()
                        and evaluation_path.resolve() != Path(generation_result.log_location).resolve()
                    ):
                        return retrieved_eval_record

                # Create a new evaluation log based on the generation log
                log_path = Path(generation_result.log_location)
                log_time = log_path.stem.split("_", 1)[0]
                source_id = fingerprint(source)
                new_log_path = self.evaluation_log_path / (
                    f"{log_time}_evaluation-{fingerprint(record_key)}_"
                    f"{source_id}{log_path.suffix}"
                )
                if new_log_path.exists():
                    # A previous score or interrupted copy may already own this path.
                    # Preserve it if publishing the refreshed metadata later fails.
                    new_log_path = new_log_path.with_name(
                        f"{new_log_path.stem}_{uuid4().hex}{new_log_path.suffix}"
                    )
                self._copy_generation_log(source, new_log_path)
                new_record = ResultRecord(
                    log_location=str(new_log_path),
                    source_generation=source,
                )
                self.update_record(record_key, new_record)
                return new_record
            else:
                raise TypeError(f"Invalid record type: {type(record_key)}")

    def _get_record_snapshot(
        self, record_key: GenerationRecord | EvaluationRecord, *,
        init_eval_record_from_generations: bool = False,
    ) -> tuple[ResultRecord | None, int]:
        with self._transaction():
            record = self.get_record(
                record_key,
                init_eval_record_from_generations=init_eval_record_from_generations,
            )
            return record, self._record_revision(record_key)

    def _get_log_at_revision(
        self, record_key: GenerationRecord | EvaluationRecord, revision: int,
    ) -> EvalLog | None:
        """Read the log belonging to a previously captured record revision."""
        with self._transaction():
            self._check_record_revision(record_key, revision)
            return self.get_log(record_key)

    def _matches_generation_source(
        self, record_key: GenerationRecord, source: GenerationSource | None
    ) -> bool:
        """Check that scoring still refers to the current successful generation."""
        with self._transaction():
            current = self.get_record(record_key)
            if (
                source is None
                or current is None
                or current.status != "success"
                or current.log_location is None
            ):
                return False
            try:
                return GenerationSource.capture(current.log_location) == source
            except OSError:
                return False

    def _copy_generation_log(self, source: GenerationSource, destination: Path) -> None:
        """Publish a complete copy only after verifying its source bytes."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=destination.parent, prefix=".generation-", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            shutil.copy(source.log_location, temporary_path)
            if GenerationSource.capture(temporary_path).sha256 != source.sha256:
                raise ValueError("Evaluation copy does not match its generation source.")
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def get_log(
        self,
        record_key: GenerationRecord | EvaluationRecord,
        *,
        init_eval_record_from_generations: bool = False,
    ) -> EvalLog | None:
        """Returns the evaluation log for the given record key.

        Args:
            record_key (GenerationRecord | EvaluationRecord): The generation
                or evaluation record to retrieve.
            init_eval_record_from_generations (bool): Whether to initialise or
                refresh an evaluation from its current successful generation.
                Defaults to False. Applies only to EvaluationRecord keys.

        Returns:
            EvalLog | None: The evaluation log, or None if a valid log does not
                exist.
        """
        with self._transaction():
            record = self.get_record(
                record_key,
                init_eval_record_from_generations=init_eval_record_from_generations,
            )
            if record is not None and record.log_location is not None:
                log_path = Path(record.log_location)
                if log_path.exists():
                    return read_eval_log(str(log_path))

    @overload
    def get_logs(
        self,
        type: Literal["generation"],
        status: RecordStatus | None = None,
    ) -> dict[GenerationRecord, EvalLog]: ...
    @overload
    def get_logs(
        self,
        type: Literal["evaluation"],
        status: RecordStatus | None = None,
    ) -> dict[EvaluationRecord, EvalLog]: ...
    def get_logs(
        self,
        type: Literal["generation", "evaluation"],
        status: RecordStatus | None = None,
    ) -> dict[GenerationRecord, EvalLog] | dict[EvaluationRecord, EvalLog]:
        """Returns a dictionary of logs for the given type and status. The dictionary
        is automatically sorted by the corresponding record keys.

        Args:
            type (Literal["generation", "evaluation"]): The type of logs to retrieve.
            status (RecordStatus | None): The status of the logs to retrieve.
                Defaults to None (i.e., retrieving all logs regardless of status).

        Returns:
            dict[GenerationRecord | EvaluationRecord, EvalLog]: A dictionary of logs.
        """
        with self._transaction():
            if type == "generation":
                records = self.records.generation
            elif type == "evaluation":
                records = self.records.evaluation
            else:
                raise ValueError(f"Invalid log type: {type}")

            results = {}
            for key, value in records.items():
                if status is not None and value.status != status:
                    continue
                if value.log_location is not None:
                    log_path = Path(value.log_location)
                    if log_path.exists():
                        eval_log = read_eval_log(str(log_path))
                        if eval_log is not None:
                            results[key] = eval_log

            return dict(sorted(results.items()))

    def _owns_generation_log(
        self, log: EvalLog, attempt_dir: Path, task_name: str, generation_id: str
    ) -> bool:
        """Check both the output location and the identity recorded by Inspect."""
        path = Path(log.location).absolute()
        attempt = attempt_dir.absolute()
        generation_root = self.generation_log_path.absolute()
        return (
            attempt.parent == generation_root / generation_id
            and path.parent == attempt
            and path.suffix in {".eval", ".json"}
            and path.is_file()
            and not any(
                item.is_symlink()
                for item in (path, attempt, attempt.parent, generation_root)
            )
            and log.eval.task == task_name
            and (log.eval.metadata or {}).get("evalsense_generation_id") == generation_id
        )

    def _recover_generation_log(
        self, attempt_dir: Path, task_name: str, generation_id: str
    ) -> EvalLog | None:
        """Read the single log belonging to the interrupted generation attempt."""
        generation_dir = self.generation_log_path / generation_id
        if attempt_dir.parent != generation_dir:
            return None
        try:
            if any(
                path.is_symlink()
                for path in (self.generation_log_path, generation_dir, attempt_dir)
            ):
                return None
            candidates = [
                path for path in attempt_dir.iterdir() if path.suffix in {".eval", ".json"}
            ]
            if len(candidates) != 1:
                return None
            log_file = candidates[0].absolute()
            if log_file.is_symlink() or not log_file.is_file():
                return None
            log = read_eval_log(str(log_file))
        except Exception as exc:
            logger.warning(f"Could not recover a generation log from {attempt_dir}: {exc}")
            return None

        if self._owns_generation_log(log, attempt_dir, task_name, generation_id):
            return log
        return None

    def _referenced_log_paths(self) -> set[Path]:
        """Return direct log and generation-source references across both maps."""
        return {
            Path(location).resolve()
            for records in (self.records.generation, self.records.evaluation)
            for record in records.values()
            for location in (
                record.log_location,
                record.source_generation.log_location
                if record.source_generation is not None
                else None,
            )
            if location is not None
        }

    def _is_referenced_log_path(
        self, path: Path, references: set[Path] | None = None
    ) -> bool:
        """Protect path aliases and files whose reference identity is uncertain."""
        if references is None:
            references = self._referenced_log_paths()
        if path.resolve() in references:
            return True
        for reference in references:
            try:
                if path.samefile(reference):
                    return True
            except FileNotFoundError:
                continue
            except OSError:
                return True
        return False

    def _is_project_log_path(self, path: Path) -> bool:
        """Accept regular log files beneath a project log root without symlinks."""
        path = path.absolute()
        if self.project_path.is_symlink():
            return False
        for root in (self.generation_log_path, self.evaluation_log_path):
            root = root.absolute()
            if path.is_relative_to(root):
                if path == root or ".." in path.relative_to(root).parts:
                    return False
                ancestors = path.parents[: path.parents.index(root) + 1]
                return (
                    path.suffix in {".json", ".eval"}
                    and not any(item.is_symlink() for item in (path, *ancestors))
                    and path.is_file()
                )
        return False

    def get_untracked_log_paths(
        self,
        type: Literal["generation", "evaluation"],
    ) -> list[Path]:
        """List unreferenced log files without reading or changing their contents.

        Searches nested attempt directories as well as the log root. Symbolic
        links and non-files are excluded. A returned path does not establish
        whether its contents are valid, complete or safe to delete.

        Args:
            type (Literal["generation", "evaluation"]): The log directory to inspect.

        Returns:
            list[Path]: Sorted paths of unreferenced JSON and Inspect log files.
        """
        with self._transaction():
            if type == "generation":
                log_path = self.generation_log_path
            elif type == "evaluation":
                log_path = self.evaluation_log_path
            else:
                raise ValueError(f"Invalid log type: {type}")

            if self.project_path.is_symlink() or log_path.is_symlink():
                return []
            known_logs = self._referenced_log_paths()
            return sorted(
                path
                for path in log_path.rglob("*")
                if self._is_project_log_path(path)
                and not self._is_referenced_log_path(path, known_logs)
            )

    def get_incomplete_logs(
        self,
        type: Literal["generation", "evaluation"],
    ) -> list[EvalLog]:
        """Read untracked logs, which may include completed, recoverable runs.

        This compatibility method does not classify logs by status. An unreadable
        log raises its reader error; use get_untracked_log_paths to inspect files
        without parsing them.

        Args:
            type (Literal["generation", "evaluation"]): The log directory to inspect.

        Returns:
            list[EvalLog]: Untracked logs in path order.
        """
        with self._transaction():
            return [
                read_eval_log(str(path)) for path in self.get_untracked_log_paths(type)
            ]

    def cleanup_incomplete_logs(self) -> None:
        """Explicitly remove readable, untracked error and cancelled logs.

        Successful, started, unreadable and referenced logs are preserved.
        Only regular project log files are eligible; symbolic links are ignored.
        Inspect the untracked paths and stop project writers before calling this
        destructive operation. Failed runs can still contain useful partial data.
        """
        with self._transaction():
            for type in ("generation", "evaluation"):
                for path in self.get_untracked_log_paths(type):
                    try:
                        log = read_eval_log(str(path))
                    except Exception as exc:
                        logger.warning(f"Preserving unreadable untracked log {path}: {exc}")
                        continue
                    if log.status not in {"error", "cancelled"}:
                        continue
                    if (
                        not self._is_project_log_path(path)
                        or self._is_referenced_log_path(path)
                    ):
                        continue
                    try:
                        path.unlink()
                    except OSError as exc:
                        logger.warning(f"Could not remove untracked log {path}: {exc}")
