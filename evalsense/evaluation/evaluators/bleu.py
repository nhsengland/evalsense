from typing import Any, cast, override

from inspect_ai.log import EvalLog
from inspect_ai.scorer import (
    Metric,
    MetricProtocol,
    SampleScore,
    Score,
    ScoreReducer,
    Scorer,
    Target,
    Value,
    mean_score,
    metric,
    score_reducer,
    scorer,
)
from inspect_ai.solver import TaskState

from evalsense.evaluation import Evaluator, ScoreCalculator
from evalsense.evaluation.evaluators._references import reference_input
from evalsense.evaluation.metric_implementation import MetricImplementation
from evalsense.utils.cache import CacheIdentityError, fingerprint


_CORPUS_AGGREGATION = "pooled_epochs"


def _bleu_reference(reference: str | list[str] | None) -> str | list[str]:
    if reference is not None:
        answers = reference_input(reference)
        if isinstance(answers, list) or answers.strip():
            return answers
    raise ValueError("BLEU requires non-empty reference text.")


class BleuPrecisionScoreCalculator(ScoreCalculator):
    """Legacy modified unigram precision calculator, without a brevity penalty.

    Retained for direct callers. The BLEU evaluator uses BleuScoreCalculator;
    unigram precision must not be interpreted as sentence or corpus BLEU.
    """

    def __init__(self):
        self.implementation = MetricImplementation.resolve("bleu")
        self.bleu_module = self.implementation.load()

    @override
    def calculate(
        self,
        *,
        prediction: str,
        input: str | None = None,
        reference: str | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> Score:
        """
        Calculates modified unigram precision, not BLEU, for one text pair.

        Args:
            prediction (str): The text of the prediction from the model.
            input (str, optional): The text of the input to the model. Ignored for BLEU.
            reference (str | list[str], optional): One answer or a list of alternatives.
            metadata (dict[str, Any], optional): Additional metadata for the score.
                Ignored for BLEU.

        Returns:
            Score: Inspect AI Score with the calculated evaluation results.
        """
        if reference is None:
            raise ValueError(
                "Reference is required for computing BLEU precision, but was None."
            )

        reference = _bleu_reference(reference)
        predictions = [prediction]
        references = [reference]

        result = self.bleu_module.compute(
            predictions=predictions, references=references
        )
        return Score(
            value=result["precisions"][0],  # type: ignore
            answer=prediction,
            metadata={
                "prediction": prediction,
                "reference": reference,
                "metric_provenance": self.implementation.provenance,
            },
        )

    @override
    async def calculate_async(
        self,
        *,
        prediction: str,
        input: str | None = None,
        reference: str | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> Score:
        """
        Asynchronously call this calculator's calculate method with the same inputs.

        Args:
            prediction (str): The text of the prediction from the model.
            input (str, optional): The text of the input to the model. Ignored for BLEU.
            reference (str | list[str], optional): One answer or a list of alternatives.
            metadata (dict[str, Any], optional): Additional metadata for the score.
                Ignored for BLEU.

        Returns:
            Score: Inspect AI Score with the calculated evaluation results.
        """
        return self.calculate(
            prediction=prediction,
            reference=reference,
            input=input,
            metadata=metadata,
            **kwargs,
        )


class BleuScoreCalculator(BleuPrecisionScoreCalculator):
    """Unsmoothed sentence BLEU-4 for one prediction and its valid references.

    Uses Evaluate's BLEU backend and its default case-sensitive 13a tokenizer,
    uniform weights over n-gram orders 1 through 4, and the brevity penalty.
    ``Score.value`` is ``result["bleu"]``, not unigram precision. Scores are in
    [0, 1]. No smoothing or effective-order adjustment is applied: missing any
    n-gram order, including predictions shorter than four tokens, gives zero.
    Such short samples provide little information for correlation analyses.

    Corpus BLEU recomputes pooled n-gram counts and the corpus brevity penalty;
    it is not the mean of these sentence scores. Original texts are retained in
    score metadata for that calculation. Sync and async calls use the same policy.
    """

    @override
    def calculate(
        self,
        *,
        prediction: str,
        input: str | None = None,
        reference: str | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> Score:
        """Compute BLEU-4 against one or more reference answers.

        Args:
            prediction (str): Complete generated text.
            input (str | None): Unused source text.
            reference (str | list[str] | None): One answer or a list of alternatives.
            metadata (dict[str, Any] | None): Unused sample metadata.
            **kwargs (Any): Unused arguments accepted by ScoreCalculator.

        Returns:
            Score: Sentence BLEU with input texts and the score definition recorded.

        Raises:
            ValueError: If a reference is missing or either text is blank.
                Backend errors propagate; no fallback score is returned.
        """
        reference = _bleu_reference(reference)
        if not prediction.strip():
            raise ValueError("Sentence BLEU requires non-empty prediction text.")
        result = self.bleu_module.compute(
            predictions=[prediction], references=[reference], max_order=4, smooth=False
        )
        result = cast(dict[str, Any], result)
        return Score(
            value=result["bleu"],
            answer=prediction,
            metadata={
                "prediction": prediction,
                "reference": reference,
                "bleu_sample_variant": "sentence_bleu_4",
                "max_order": 4,
                "smooth": False,
                "metric_provenance": self.implementation.provenance,
            },
        )


@score_reducer(name="bleu_epochs")
def bleu_epochs() -> ScoreReducer:
    """Keep the mean sentence score and every text pair for corpus BLEU."""
    mean = mean_score()

    def reduce(scores: list[Score]) -> Score:
        if not scores:
            raise ValueError("Corpus BLEU requires at least one observation.")
        observations = [score.metadata or {} for score in scores]
        # Inspect groups by str(sample_id), which can merge 1 and "1".
        sample_id = observations[0].get("bleu_sample_id")
        epochs: set[int] = set()
        for obs in observations:
            if (
                type(sample_id) not in (int, str)
                or obs.get("bleu_sample_id") != sample_id
            ):
                raise ValueError("Corpus BLEU requires a single sample ID per group.")
            epoch = obs.get("bleu_epoch")
            if type(epoch) is not int or epoch < 1 or epoch in epochs:
                raise ValueError(
                    f"Invalid or duplicate BLEU epoch {epoch!r} for sample {sample_id!r}."
                )
            epochs.add(epoch)

        reduced = mean(scores)
        reduced.metadata = {"bleu_observations": observations}
        return reduced

    return reduce


def _observations(score: Score) -> list[dict[str, Any]]:
    metadata = score.metadata or {}
    if "bleu_observations" in metadata:
        observations = metadata["bleu_observations"]
        if not isinstance(observations, list) or not observations:
            raise ValueError("Expected a non-empty list of BLEU observations.")
        return observations
    # Inspect's numeric reducers retain only the first metadata dictionary
    # but drop explanations that differ across epochs. Reject that lossy path
    # even when two predictions are identical.
    if "bleu_epoch" in metadata and score.explanation is None:
        raise ValueError("Repeated corpus BLEU requires epochs_reducer=bleu_epochs().")
    return [metadata]


def _epoch_count(log: EvalLog) -> int:
    """Require complete, equally weighted samples before Inspect groups them."""
    if not log.samples:
        raise ValueError("Corpus BLEU requires a non-empty generation log.")
    count = log.eval.config.epochs
    if count is None:
        count = max(sample.epoch for sample in log.samples)
    seen: dict[str, set[int]] = {}
    for sample in log.samples:
        epochs = seen.setdefault(str(sample.id), set())
        if sample.error is not None:
            raise ValueError(
                f"Failed BLEU generation for sample {sample.id!r}, epoch {sample.epoch}."
            )
        if not 1 <= sample.epoch <= count or sample.epoch in epochs:
            raise ValueError(
                f"Invalid or duplicate BLEU epoch {sample.epoch} for sample {sample.id!r}."
            )
        epochs.add(sample.epoch)
    for sample_id, epochs in seen.items():
        if len(epochs) != count:
            raise ValueError(
                f"Incomplete BLEU sample {sample_id!r}: expected {count} epochs, "
                f"found {len(epochs)}."
            )
    return count


def _supports_pooling(reducer: Any) -> bool:
    if isinstance(reducer, list):
        if len(reducer) != 1:
            return False
        reducer = reducer[0]
    if isinstance(reducer, str):
        return reducer in ("mean", "bleu_epochs")
    if not callable(reducer):
        return False
    # Match registered parameters as well as names. A custom value conversion
    # changes the sentence mean and must not silently become the default mean.
    try:
        return fingerprint(reducer) in {
            fingerprint(mean_score()),
            fingerprint(bleu_epochs()),
        }
    except CacheIdentityError:
        return False


class _CorpusBleuEvaluator(Evaluator):
    @override
    def score_options(self, log: EvalLog, options: dict[str, Any]) -> dict[str, Any]:
        if _epoch_count(log) == 1:
            return options
        requested = options.get("epochs_reducer")
        if requested is None:
            requested = log.eval.config.epochs_reducer
        if requested is not None and not _supports_pooling(requested):
            raise ValueError(
                "Corpus BLEU requires a single mean or bleu_epochs reducer."
            )
        return {**options, "epochs_reducer": bleu_epochs()}


def bleu_metric(
    *, implementation: MetricImplementation | None = None
) -> MetricProtocol:
    """
    Base metric for BLEU scores.

    Args:
        implementation (MetricImplementation | None): Pinned implementation shared
            with the sample scorer. Defaults to the supported BLEU implementation.

    Rejects input scores with absent or different implementation provenance.
    Historical scores must be rescored before recomputing this corpus metric.

    Returns:
        MetricProtocol: A function that computes BLEU scores.
    """

    implementation = implementation or MetricImplementation.resolve("bleu")

    def metric(scores: list[SampleScore]) -> Value:
        observations = [obs for sample in scores for obs in _observations(sample.score)]
        if not observations:
            raise ValueError("Corpus BLEU requires at least one observation.")
        if any(
            not isinstance(obs, dict)
            or obs.get("metric_provenance") != implementation.provenance
            for obs in observations
        ):
            raise ValueError(
                "Corpus BLEU requires scores from the same recorded metric implementation."
            )
        for obs in observations:
            text = obs.get("prediction")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Corpus BLEU requires non-empty prediction text.")

        predictions = [obs["prediction"] for obs in observations]
        references = [_bleu_reference(obs.get("reference")) for obs in observations]
        # Evaluate selects one input schema for the entire batch. Keep all
        # alternatives grouped with their prediction in a mixed corpus.
        if any(isinstance(ref, list) for ref in references):
            references = [[ref] if isinstance(ref, str) else ref for ref in references]
        bleu_module = implementation.load()
        result = bleu_module.compute(
            predictions=predictions, references=references, max_order=4, smooth=False
        )
        result = cast(dict[str, Any], result)
        return result["bleu"]

    return metric


def get_bleu_evaluator(
    name: str = "BLEU",
    scorer_name: str = "Sentence BLEU",
    metrics: list[Metric | dict[str, list[Metric]]]
    | dict[str, list[Metric]]
    | None = None,
    *,
    version: str | None = None,
) -> Evaluator:
    """
    Return sentence BLEU-4 scores with a separately labelled corpus BLEU metric.

    Correlation and meta-evaluation consume unsmoothed sentence BLEU-4. The default
    aggregate is ``<name> (corpus)``, recomputed from the input texts; it is not a
    mean sentence score. Supply ``metrics=[mean()]`` to request the latter instead.
    The pipeline pools every sample and epoch. When scoring repeated generations
    directly with Inspect, pass ``epochs_reducer=bleu_epochs()``.
    See BleuScoreCalculator for tokenization and short-input behavior.

    Re-score under a fresh evaluator name or project when migrating from legacy
    unigram scores. Existing cached logs are not converted or invalidated here.

    Args:
        name (str): The evaluator name and prefix for the corpus metric. Defaults to "BLEU".
        scorer_name (str): The name of the internal scorer. Defaults to "Sentence BLEU".
        metrics (list[Metric | dict[str, list[Metric]]] | dict[str, list[Metric]] | None):
            The metrics to use for the evaluation. If `None`, the default metric
            will be used (unsmoothed corpus BLEU-4).

        version (str | None): Cache version for custom code or external resources.

    Returns:
        Evaluator: An evaluator for BLEU scores.
    """
    cache_parameters = {
        "method": "bleu",
        "reference_policy": "multi_reference_bleu",
        "scorer_name": scorer_name,
        "metrics": metrics,
    }

    bleu_calculator = BleuScoreCalculator()

    @metric(name=f"{name} (corpus)")
    def bleu(*, aggregation: str = _CORPUS_AGGREGATION) -> MetricProtocol:
        if aggregation != _CORPUS_AGGREGATION:
            raise ValueError(f"Unsupported corpus BLEU aggregation {aggregation!r}.")
        return bleu_metric(implementation=bleu_calculator.implementation)

    use_corpus = metrics is None
    if metrics is None:
        cache_parameters["corpus_aggregation"] = _CORPUS_AGGREGATION
        # Inspect persists explicit metric arguments in EvalMetric.params.
        metrics = [bleu(aggregation=_CORPUS_AGGREGATION)]

    @scorer(name=scorer_name, metrics=metrics)
    def sentence_bleu_scorer() -> Scorer:
        async def score(state: TaskState, target: Target):
            result = await bleu_calculator.calculate_async(
                prediction=state.output.completion, reference=list(target)
            )
            if use_corpus:
                assert result.metadata is not None
                result.metadata["bleu_sample_id"] = state.sample_id
                result.metadata["bleu_epoch"] = state.epoch
                result.explanation = (
                    f"Sentence BLEU-4 for sample {state.sample_id!r}, "
                    f"epoch {state.epoch}."
                )
            return result

        return score

    evaluator_type = _CorpusBleuEvaluator if use_corpus else Evaluator
    return evaluator_type(
        name,
        version=version,
        cache_parameters=cache_parameters,
        scorer=sentence_bleu_scorer(),
        implementation=bleu_calculator.implementation,
    )
