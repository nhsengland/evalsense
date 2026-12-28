from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from inspect_ai import Task, eval, eval_retry, score, task
from inspect_ai.dataset import Dataset
from inspect_ai.log import EvalLog, write_eval_log
from inspect_ai.model import GenerateConfig, Model, get_model
from tqdm.auto import tqdm

from evalsense.evaluation import (
    Evaluator,
    ExperimentBatchConfig,
    ExperimentConfig,
    ExperimentDefinitions,
    GenerationRecord,
    ResultRecord,
    ScorerFactory,
)
from evalsense.logging import get_logger
from evalsense.generation import ModelConfig
from evalsense.utils.cache import fingerprint
from evalsense.utils.files import to_safe_filename
from evalsense.workflow.project import Project, ProjectConflictError

logger = get_logger(__name__)


class Pipeline:
    """A pipeline for evaluating LLMs."""

    def __init__(
        self,
        experiments: ExperimentDefinitions,
        project: Project,
        maintain_order: bool = False,
    ):
        """Initializes a new Pipeline.

        Args:
            experiments (ExperimentBatchConfig | ExperimentConfig | list[ExperimentBatchConfig | ExperimentConfig]):
                The experiments to run in the pipeline.
            project (Project): The project in which to track the results and outputs.
            maintain_order (bool): Whether to maintain the order of the experiments or
                whether to reorder them to reduce the number of model loads. Defaults
                to False.
        """
        # Standardize experiments to a list of ExperimentConfigs
        if not isinstance(experiments, list):
            experiments = [experiments]
        all_experiments: list[ExperimentConfig] = []
        for experiment in experiments:
            if isinstance(experiment, ExperimentBatchConfig):
                experiment.validate()
                all_experiments.extend(experiment.all_experiments)
            else:
                all_experiments.append(experiment)
        # Reject unsafe configurations and establish cache identities before
        # any generation, evaluation, or persistent record access.
        for experiment in all_experiments:
            experiment.model_config.validate()
            if (
                experiment.evaluator is not None
                and experiment.evaluator.model_config is not None
            ):
                experiment.evaluator.model_config.validate()
            _ = experiment.generation_record
            if experiment.evaluator is not None:
                _ = experiment.evaluation_record
        self.experiments = all_experiments
        self.project = project
        self._maintain_order = maintain_order
        self._active_model_config: ModelConfig | None = None
        self._active_model: Model | None = None

    @property
    def generation_experiments(self):
        """Returns unique generation stages of the experiments."""
        experiments = {e.generation_record: e for e in self.experiments}
        experiments_list = list(experiments.values())
        if not self._maintain_order:
            # Sort experiments to minimise model loads
            experiments_list = sorted(
                experiments_list, key=lambda x: x.model_config.name
            )
        return experiments_list

    @property
    def evaluation_experiments(self):
        """Returns unique evaluation stages of the experiments."""
        experiments = {e.evaluation_record: e for e in self.experiments}
        experiments_list = list(experiments.values())
        if not self._maintain_order:
            # Sort experiments to minimise model loads
            experiments_list = sorted(
                experiments_list,
                key=lambda x: "" if x.evaluator is None else x.evaluator.model_name,
            )
        return experiments_list

    def _cleanup_active_model(self):
        """Cleans up the active model if it exists."""
        if self._active_model is not None:
            logger.info(
                f"🧹 Cleaning up model{' ' + self._active_model_config.name if self._active_model_config else ''}."
            )
            self._active_model.api.close()
            if hasattr(self._active_model.api, "_server_resolved"):
                # FIXME: Temporary Inspect AI fix, as Inspect does not re-resolve the server after the provider is closed
                self._active_model.api._server_resolved = False  # type: ignore
            if hasattr(self._active_model.api, "_server") and hasattr(
                self._active_model.api._server,  # type: ignore
                "base_url",
            ):
                # FIXME: Temporary Inspect AI fix, as Inspect does not reset the base_url after the provider is closed
                new_base_url = None
                if (
                    self._active_model_config
                    and "base_url" in self._active_model_config.model_args
                ):
                    new_base_url = self._active_model_config.model_args["base_url"]
                self._active_model.api._server.base_url = new_base_url  # type: ignore

            self._active_model_config = None
            self._active_model = None

    def _load_model(
        self,
        new_model_config: ModelConfig,
    ) -> Model:
        """Gets the model for the current experiment.

        Args:
            new_model_config (ModelConfig): The model configuration for the new model
                to be loaded.

        Returns:
            Model: The model for the current experiment.
        """
        new_model_config.validate()
        if new_model_config != self._active_model_config:
            logger.info(f"▶️  Loading model {new_model_config.name}.")

            # Loading a new model — clean up the previous one
            self._cleanup_active_model()

            # Prepare the new model
            if isinstance(new_model_config.model, Model):
                new_model = new_model_config.model
            else:
                new_model = get_model(
                    model=new_model_config.model,
                    **new_model_config.model_args,
                    config=GenerateConfig(**new_model_config.generation_args),
                    memoize=False,
                )

            self._active_model_config = new_model_config
            self._active_model = new_model

            return new_model

        # Reusing the previous model
        return cast(Model, self._active_model)

    def _generate_on_dataset(
        self,
        experiment: ExperimentConfig,
        inspect_dataset: Dataset,
        force_rerun: bool,
        eval_kwargs: dict[str, Any] | None,
        eval_retry_kwargs: dict[str, Any] | None,
    ) -> bool:
        """Return whether this run has a generation available for scoring.

        Args:
            experiment (ExperimentConfig): The experiment configuration.
            inspect_dataset (Dataset): The dataset to process.
            force_rerun (bool): Whether to force rerun the experiment.
            eval_kwargs (dict[str, Any], optional): Additional arguments to pass
                to the Inspect eval function. Defaults to empty dictionary when
                None.
            eval_retry_kwargs (dict[str, Any], optional): Additional arguments
                to pass to the Inspect eval function for retrying failed tasks.
                Defaults to empty dictionary when None.
        """
        record_key = experiment.generation_record
        prev_record, expected_revision = self.project._get_record_snapshot(record_key)
        replacing_success = prev_record is not None and prev_record.status == "success"
        if replacing_success and not force_rerun:
            logger.info("Generation completed in another operation; skipping.")
            return True
        generation_id = fingerprint(record_key)
        attempt_dir = self.project.generation_log_path / generation_id / uuid4().hex
        attempt_dir.mkdir(parents=True)

        # Inspect AI logs can only include serialisible task arguments, so we
        # need to use a closure to pass the dataset and solvers to the task.
        @task
        def create_task(task_name: str) -> Task:
            """Creates an Inspect AI task for the experiment.

            Args:
                task_name (str): The name of the task.

            Returns:
                Task: The Inspect AI task.
            """
            return Task(
                dataset=inspect_dataset,
                solver=experiment.generation_steps.steps,
                name=task_name,
                metadata={"evalsense_generation_id": generation_id},
            )

        # We need to create the task even when resuming from a previous log,
        # otherwise Inspect will not be able to resolve it.
        inspect_task = create_task(to_safe_filename(record_key.label))
        previous_log = None
        if not force_rerun and prev_record is not None and prev_record.log_location:
            path = Path(prev_record.log_location)
            if path.parent.parent.absolute() == attempt_dir.parent.absolute():
                candidate = self.project._recover_generation_log(
                    path.parent, inspect_task.name, generation_id
                )
                if (
                    candidate is not None
                    and Path(candidate.location) == path.absolute()
                    and candidate.status != "success"
                ):
                    previous_log = candidate

        # Keep a successful result visible while its replacement runs. Commit
        # against the original revision so a concurrent writer cannot be lost.
        if not replacing_success:
            started = (
                prev_record.model_copy(update={"status": "started"})
                if previous_log is not None and prev_record is not None
                else ResultRecord()
            )
            expected_revision = self.project.update_record(
                record_key, started, keep_previous_log=True,
                expected_revision=expected_revision,
            )
        try:
            if previous_log is None:
                eval_logs = eval(
                    tasks=inspect_task,
                    model=self._active_model,
                    log_dir=str(attempt_dir),
                    score=False,
                    **(eval_kwargs or dict()),
                )
            else:
                logger.info(f"Retrying generation using log: {previous_log.location}")
                eval_logs = eval_retry(
                    tasks=previous_log,
                    log_dir=str(attempt_dir),
                    **(eval_retry_kwargs or dict()),
                )
        except ProjectConflictError:
            raise
        except (Exception, KeyboardInterrupt) as exc:
            message = str(exc) or type(exc).__name__
            if replacing_success:
                logger.error(
                    f"Forced generation failed. Keeping the previous result: {message}"
                )
                if isinstance(exc, KeyboardInterrupt):
                    raise
                return False
            recovered = self.project._recover_generation_log(
                attempt_dir, inspect_task.name, generation_id
            )
            if (
                recovered is not None and previous_log is not None
                and recovered.eval.task_id != previous_log.eval.task_id
            ):
                recovered = None
            self.project.update_record(
                record_key,
                ResultRecord(
                    status="error",
                    error_message=message,
                    log_location=recovered.location if recovered is not None else None,
                ),
                keep_previous_log=True,
                expected_revision=expected_revision,
            )
            logger.error(f"Generation failed: {message}")
            if isinstance(exc, KeyboardInterrupt):
                raise
            return False

        # Check generation status and update the project record
        status = "error"
        error_message = "Unknown error"
        log_location = None
        if len(eval_logs) != 1:
            error_message = f"Expected one generation log, received {len(eval_logs)}."
            logger.error(error_message)
        elif (
            not self.project._owns_generation_log(
                eval_logs[0], attempt_dir, inspect_task.name, generation_id
            )
            or (previous_log and eval_logs[0].eval.task_id != previous_log.eval.task_id)
        ):
            error_message = "Returned generation log does not belong to this attempt."
            logger.error(error_message)
        else:
            eval_log = eval_logs[0]
            log_location = eval_log.location

            if eval_log.status == "error":
                if eval_log.error is not None:
                    error_message = eval_log.error.message
                logger.error(f"❌  Generation failed due to an error: {error_message}")
            elif eval_log.status == "cancelled":
                error_message = "Generation was cancelled."
                logger.error("❌  Generation was cancelled.")
            elif eval_log.status == "started":
                error_message = "Generation was started but did not run to completion."
                logger.error(
                    "❌  Generation was started but did not run to completion."
                )
            elif eval_log.status == "success":
                status = "success"
                error_message = None
        if replacing_success:
            if status != "success":
                logger.warning("Keeping the previous successful generation.")
                return False
            # A successful in-memory result alone cannot replace a usable log.
            saved = self.project._recover_generation_log(
                attempt_dir, inspect_task.name, generation_id
            )
            if (
                saved is None
                or saved.status != "success"
                or saved.location != log_location
                or saved.eval.task_id != eval_logs[0].eval.task_id
                or saved.eval.run_id != eval_logs[0].eval.run_id
            ):
                logger.error(
                    "Could not verify the replacement log. Keeping the previous result."
                )
                return False
        self.project.update_record(
            record_key,
            ResultRecord(
                status=status, error_message=error_message, log_location=log_location
            ),
            keep_previous_log=replacing_success,
            expected_revision=expected_revision,
        )
        if status == "success":
            logger.info(
                f"✅  Generation for {record_key.label} completed successfully."
            )
        return status == "success"

    def generate(
        self,
        show_progress: bool = True,
        force_rerun: bool = False,
        force_reload: bool = False,
        eval_kwargs: dict[str, Any] | None = None,
        eval_retry_kwargs: dict[str, Any] | None = None,
    ):
        """Runs the generation stage of the pipeline.

        Args:
            show_progress (bool, optional): Whether to show a progress bar.
                Defaults to True.
            force_rerun (bool, optional): Whether to force rerunning the experiments.
                Defaults to False.
            force_reload (bool, optional): Whether to force reloading and
                reprocessing the datasets. Defaults to False.
            eval_kwargs (dict[str, Any], optional): Additional arguments to pass
                to the Inspect eval function. Defaults to empty dictionary when
                None.
            eval_retry_kwargs (dict[str, Any], optional): Additional arguments
                to pass to the Inspect eval function for retrying failed tasks.
                Defaults to empty dictionary when None.
        """
        self._generate(
            show_progress, force_rerun, force_reload, eval_kwargs, eval_retry_kwargs
        )

    def _generate(
        self,
        show_progress: bool,
        force_rerun: bool,
        force_reload: bool,
        eval_kwargs: dict[str, Any] | None,
        eval_retry_kwargs: dict[str, Any] | None,
    ) -> set[GenerationRecord]:
        """Return the keys that failed during this invocation only."""
        failed: set[GenerationRecord] = set()
        for experiment in tqdm(
            self.generation_experiments,
            disable=not show_progress,
            desc="Experiment Generation",
        ):
            logger.info(
                f"🔄  Starting generation for {experiment.generation_record.label}"
            )

            # Check if we we already have existing generations
            prev_record = self.project.get_record(
                experiment.generation_record,
            )
            if (
                prev_record is not None
                and prev_record.status == "success"
                and not force_rerun
            ):
                logger.info("⏭️  Generation skipped — already completed.")
                continue

            # Load the dataset
            logger.info(f"▶️  Loading dataset {experiment.dataset_manager.name}.")
            dataset_manager = experiment.dataset_manager
            hf_dataset = dataset_manager.load(
                retrieve=not force_reload,
                cache=True,
                force_retrieve=force_reload,
            )

            # Preprocess the dataset
            logger.info(
                "▶️  Preprocessing dataset with task preprocessor "
                f"{experiment.task_preprocessor.name}."
            )
            task_preprocessor = experiment.task_preprocessor
            inspect_dataset = task_preprocessor(
                hf_dataset,
                dataset_manager,
                field_spec=experiment.field_spec,
                force_reprocess=force_reload,
            )

            self._load_model(experiment.model_config)

            succeeded = self._generate_on_dataset(
                experiment,
                inspect_dataset,
                force_rerun=force_rerun,
                eval_kwargs=eval_kwargs,
                eval_retry_kwargs=eval_retry_kwargs,
            )
            if not succeeded:
                failed.add(experiment.generation_record)
        self._cleanup_active_model()
        logger.info("✨  Generation tasks completed.")
        return failed

    def evaluate(
        self,
        show_progress: bool = True,
        force_rerun: bool = False,
        score_kwargs: dict[str, Any] | None = None,
    ):
        """Runs the evaluation stage of the pipeline.

        Args:
            show_progress (bool, optional): Whether to show a progress bar.
                Defaults to True.
            force_rerun (bool, optional): Rescore the current successful
                generation even when its evaluation is already complete. Does
                not generate new outputs. Defaults to False.
            score_kwargs (dict[str, Any], optional): Additional arguments to pass
                to the Inspect score function. Defaults to empty dictionary when
                None.
        """
        self._evaluate(show_progress, force_rerun, score_kwargs, failed=set())

    def _evaluate(
        self,
        show_progress: bool,
        force_rerun: bool,
        score_kwargs: dict[str, Any] | None,
        failed: set[GenerationRecord],
    ) -> None:
        # A retained success belongs to an earlier run, not this attempt.
        experiments_to_evaluate = [
            experiment
            for experiment in self.evaluation_experiments
            if experiment.evaluator is not None
            and (not failed or experiment.generation_record not in failed)
        ]
        for experiment in tqdm(
            experiments_to_evaluate,
            disable=not show_progress,
            desc="Experiment Evaluation",
        ):
            logger.info(
                f"🔄  Starting evaluation for {experiment.evaluation_record.label}"
            )

            # Check if we have a record from the generations.
            prev_record, expected_revision = self.project._get_record_snapshot(
                experiment.evaluation_record,
                init_eval_record_from_generations=True,
            )
            if prev_record is None or prev_record.log_location is None:
                logger.error("❌  Evaluation skipped — no valid generations found.")
                continue
            if prev_record.status == "success" and not force_rerun:
                logger.info("⏭️  Evaluation skipped — already completed.")
                continue

            # Prepare the scorer
            # Safe cast, as we filtered out any None evaluators above
            evaluator = cast(Evaluator, experiment.evaluator)
            scorer = evaluator.scorer
            if isinstance(scorer, ScorerFactory):
                if evaluator.model_config is None:
                    logger.error(
                        "❌  Using ScorerFactory as a scorer for evaluation requires a "
                        "model config to specify the used model. Skipping evaluation."
                    )
                    continue
                scorer = scorer.create_scorer(self._load_model(evaluator.model_config))

            # Retrieve the initial evaluation log.
            init_score_log = self.project._get_log_at_revision(
                experiment.evaluation_record, expected_revision,
            )
            if init_score_log is None:
                logger.error(
                    "❌  Couldn't load initial evaluation log. Skipping evaluation."
                )
                continue

            # Try scoring the model outputs in the log
            exception = None
            try:
                score_log = score(
                    log=init_score_log,
                    scorers=scorer,
                    action="overwrite",
                    **evaluator.score_options(init_score_log, score_kwargs or {}),
                )
            except ProjectConflictError:
                raise
            except BaseException as e:
                score_log = self.project._get_log_at_revision(
                    experiment.evaluation_record, expected_revision
                )
                exception = e
            score_log = cast(EvalLog, score_log)
            write_eval_log(score_log, location=score_log.location)

            # Check scoring status and update the project record
            status = "error"
            error_message = "Unknown error"
            log_location = None
            if not score_log:
                error_message = "No log returned from evaluation."
                logger.error("❌  Evaluation failed: no log returned from evaluation.")
            else:
                log_location = score_log.location
                if score_log.status == "error" or exception is not None:
                    if score_log.error is not None:
                        error_message = score_log.error.message
                    elif exception is not None:
                        error_message = str(exception)
                    logger.error(
                        f"❌  Evaluation failed due to an error: {error_message}"
                    )
                elif score_log.status == "cancelled":
                    error_message = "Evaluation was cancelled."
                    logger.error("❌  Evaluation was cancelled.")
                elif score_log.status == "success" and not self.project._matches_generation_source(
                    experiment.generation_record, prev_record.source_generation
                ):
                    error_message = "Generation source changed during evaluation. Rerun evaluation."
                    logger.error(error_message)
                elif score_log.status == "success":
                    status = "success"
                    error_message = None
            self.project.update_record(
                experiment.evaluation_record,
                ResultRecord(
                    status=status,
                    error_message=error_message,
                    log_location=log_location,
                    source_generation=prev_record.source_generation,
                ),
                expected_revision=expected_revision,
            )
            if status == "success":
                logger.info(
                    f"✅  Evaluation for {experiment.evaluation_record.label} "
                    "completed successfully."
                )

            # Perform cleanup if needed
            if evaluator.cleanup_fun is not None:
                try:
                    evaluator.cleanup_fun()
                except Exception as e:
                    logger.error(
                        f"❌  Error during cleanup for {evaluator.name}: {e}. "
                        "Please check the evaluator's cleanup function."
                    )

            # If user interrupted the evaluation, raise KeyboardInterrupt
            if isinstance(exception, KeyboardInterrupt):
                logger.critical("🛑  Execution was interrupted.")
                raise KeyboardInterrupt()

        self._cleanup_active_model()
        logger.info("✨  Evaluation tasks completed.")

    def run(
        self,
        show_progress: bool = True,
        force_rerun: bool = False,
        force_reload: bool = False,
        eval_kwargs: dict[str, Any] | None = None,
        eval_retry_kwargs: dict[str, Any] | None = None,
        score_kwargs: dict[str, Any] | None = None,
    ):
        """Runs the pipeline.

        Args:
            show_progress (bool, optional): Whether to show a progress bar.
                Defaults to True.
            force_rerun (bool, optional): Generate new outputs and score that
                new generation, replacing cached results. Defaults to False.
            force_reload (bool, optional): Whether to force reloading and
                reprocessing the datasets. Defaults to False.
            eval_kwargs (dict[str, Any], optional): Additional arguments to pass
                to the Inspect eval function. Defaults to empty dictionary when
                None.
            eval_retry_kwargs (dict[str, Any], optional): Additional arguments
                to pass to the Inspect eval function for retrying failed tasks.
                Defaults to empty dictionary when None.
            score_kwargs (dict[str, Any], optional): Additional arguments to pass
                to the Inspect score function. Defaults to empty dictionary when
                None.
        """
        failed = self._generate(
            show_progress=show_progress,
            force_rerun=force_rerun,
            force_reload=force_reload,
            eval_kwargs=eval_kwargs,
            eval_retry_kwargs=eval_retry_kwargs,
        )
        self._evaluate(
            failed=failed,
            show_progress=show_progress,
            force_rerun=force_rerun,
            score_kwargs=score_kwargs,
        )
