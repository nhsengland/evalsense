# Changelog

All notable changes to this project will be documented in this file.

Instructions on how to update this Changelog are available in the `Updating the Changelog` section of the [`CONTRIBUTING.md`](./CONTRIBUTING.md). This project follows [semantic versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Breaking changes
- `ModelConfig` records the generation settings of a supplied Inspect model and rejects conflicting `generation_args`. Configure the model before passing it, or pass its name to apply overrides. Older generations and judge scores from supplied models remain readable but are recomputed on the next run. Check the original logs before comparing historical results.
- G-Eval now requires a complete integer response within its rating scale before weighting. G-Eval and QAGS record a new judge-input protocol in cache identities; use fresh evaluation identities when comparing results and retain historical logs.
- Concurrent updates or removals of the same project record now raise `ProjectConflictError` instead of silently replacing newer metadata. Reset projects require fresh instances. Use public mutation methods and updated writers throughout a shared project.
- QAGS keeps its public name while changing answer validation and generated-question handling. Malformed answers, empty question sets and incomplete answer batches now raise `QagsValidationError` rather than producing scores; duplicate generated questions count once. Existing scores are not directly comparable: use a new evaluator version or name, or a fresh project, and preserve historical logs.

- Built-in BLEU, ROUGE and BERTScore evaluations now have implementation-aware cache identities. Historical entries remain readable but are not reused. The standard analysers reject mixed or unrecorded implementations under the same labels; analyse legacy results separately.
- The BLEU evaluator now records unsmoothed sentence BLEU-4 instead of unigram precision. The default scorer is `Sentence BLEU`; the aggregate is `<evaluator name> (corpus)`.

  Re-score under a new evaluator name or in a fresh project; existing caches and notebook outputs are unchanged. Update result-column selectors. The legacy `BleuPrecisionScoreCalculator` remains available for direct unigram-precision callers.
- BERTScore rejects inputs exceeding a declared tokenizer/model limit or whose length capability cannot be determined, rather than returning scores for truncated text. XLNet's explicit no-fixed-limit declaration is supported; finite tokenizer limits still apply.
- Custom solvers, preprocessing functions, and sample mappers now require explicit cache versions. Existing name-only cache entries remain readable but are not reused.
- Model configuration rejects inline credential fields, non-public headers, credential-bearing URLs and opaque objects. Configure provider authentication through environment variables or its credential chain. Use plain public configuration values.
- Meta-evaluation now requires an explicit complete set of at least two tier IDs. Results are separated by experiment/scorer identity, with exclusion counts and confidence intervals. Duplicate observations and mixed epochs are rejected.
- Per-sample BERTScore now rejects `idf=True` and IDF dictionaries. Only `idf=False` is supported by the current backend.

### Enhancements
- G-Eval accepts an optional caller-defined system prompt alongside its user template. QAGS prompt builders may return a pair of caller-defined messages, and can be passed through QagsPromptConfig. Both evaluators accept optional custom input-screening functions and provide an opt-in instruction-phrase screen. Existing single-message prompts remain supported.
- Add read-only discovery of untracked JSON and Inspect log paths, including nested generation attempts.
- Record the source generation log path and SHA256 in evaluation results, including failed scores. Older metadata remains readable.
- Record the G-Eval integer-response protocol in score metadata and evaluator cache identities so new evaluations do not reuse scores parsed under the previous policy.
- Show the dataset version and optional experiment name next to the generation ID in summary tables.
- Accept one balanced quote, Markdown emphasis or inline-code wrapper around a complete QAGS answer. Recognise unspaced question-list prefixes before letters while preserving decimals and signed values. Generic strict parsing is available in `evalsense.utils.text`; legacy extraction utilities remain unchanged.
- Include declared configuration and component versions in generation, preprocessing and evaluation cache identities, with separate evaluator log files.
- Deliberate two-tier meta-evaluations report pairwise ordering accuracy, concordant/discordant counts and Wilson intervals on the mean-correlation scale. Ties remain explicit exclusions. Three-or-more-tier designs retain sample-level bootstrap intervals.

### Bug fixes
- Corpus BLEU now pools prediction/reference pairs across all epochs (#69). The pipeline keeps the mean sentence score per sample. Direct Inspect callers scoring repeated generations should pass `epochs_reducer=bleu_epochs()`.
- Reject incompatible categorical class mappings before casting and concatenating dataset splits. Dictionary loading preserves each split's original mappings.
- Protect generation logs referenced only by evaluation provenance during untracked-log inspection and explicit cleanup.
- Limit explicit untracked-log cleanup to readable error or cancelled logs inside the project. Preserve successful, started and unreadable files, and ignore symbolic links.
- Preserve unregistered generation and evaluation logs when opening a project. Loading no longer deletes files that may be recoverable after an interrupted run.
- Preserve unrelated registrations from concurrent project instances with locked reload-modify-commit transactions, per-record revisions and atomic metadata replacement.
- Keep referenced logs until metadata commits, protect current generation-source references, and avoid replacing existing score files during a failed evaluation refresh.
- Retain pipeline revision expectations across model execution, scoring, retries and failures, and recheck generation provenance during the final evaluation commit.
- Reject a successful evaluation if its generation was replaced or removed while scoring. Retain the attempted source for diagnosis and retry.
- Mark previous successful evaluations as needing scoring after their generation is replaced. Preserve their source references and exclude them from successful result summaries.
- Keep distinct generation attempts in separate evaluation logs, including byte-identical files in different attempt directories.
- Refresh evaluations when their source generation changes, including forced reruns and older results without recorded provenance.
- Reject fractional or non-finite G-Eval scale inputs in the web UI instead of silently truncating them to integers.
- Reject malformed G-Eval rating tokens without deleting internal characters. Invalid probability mass raises a validation error rather than relying on assertions. Complete multi-token rating probabilities remain tracked in #68.
- Reject invalid G-Eval rating scales before requesting a judge response, including zero-width normalisation and non-integer endpoints.
- Require a complete in-range integer rating instead of extracting numeric fragments from G-Eval responses. Previously scored results are unchanged; use a new evaluator version when re-scoring them.
- Keep distinct generation configurations on separate rows in tabular summaries. The new `generation_id` column identifies the stored configuration.
- Build evaluation logs only from successful generations, including when reopening an older project or forcing a scoring run.
- Retry from a saved log only when it belongs to the current experiment. Start a fresh run for older logs that cannot establish ownership.
- Keep a shared log until the last generation or evaluation record pointing to it is removed.
- Require a single matching generation log before accepting the result returned by Inspect.
- After generation fails, keep a diagnostic log only when the attempt directory contains one readable log with matching task and experiment metadata.
- Store each generation attempt in its own log directory and include its experiment fingerprint in Inspect task metadata.
- Record the original generation or retry error when Inspect raises. Untracked project logs can no longer mark the failed call as successful.
- Prevent unparseable ternary QAGS answers from being scored as matching unknowns, and validate judge comparison responses as complete binary answers.
- Restart dataset downloads from byte zero when a server ignores a range request or returns an invalid byte range. Check the completed file size before replacing the dataset file. Downloads without a comparable byte count require a configured hash.
- Resume interrupted downloads from the last written byte when the server confirms a matching strong ETag. Restart older partial downloads without a validator. Discard partial files that fail verification.
- Pin Evaluate metric scripts to full commits, check their loaded content hashes (including cached fallbacks), and record Python/runtime package versions in scores and project records. BERTScore reloads and corpus BLEU use the same pinned definition.
- Preserve integer counts in sparse summary tables and return identity columns when no aggregate metrics are available.
- ROUGE now scores alternative answers separately and takes the best F-measure for each variant (#56). Recreate the evaluator to rescore existing generations.
- Keep alternative answers grouped by prediction in sentence and corpus BLEU (#56).
- Use all four modified n-gram precisions and the brevity penalty in BLEU sample-level analyses.
- BERTScore now checks each accepted answer against the context limit and scores them as alternatives (#56).
- Validate prediction and reference token lengths, including special tokens, before BERTScore embedding computation.
- Reject duplicate summary cells, including repeated equal values.
- Pair metric correlations by generation, source run, sample and epoch; reject duplicate observations, preserve scorer identities and report finite-pair counts.
- Distinguish identically labelled aggregates from different evaluators, scorers and reducers in summary tables.
- Check model and judge options before records or model calls, including after mutation. UI validation errors no longer echo input; unsafe legacy UI configurations are hidden.
- Prevent incomplete two-tier and undefined meta-evaluation correlations from silently inflating the reported mean. Report failed/missing logs and unestimable intervals.
- Prevent BERTScore from fitting IDF weights to a single reference or silently ignoring a supplied IDF dictionary.
- Show the standard evaluation summary in the web UI when logs contain aggregate metrics only. If correlations fail validation, keep the summary visible and report the reason.

### Documentation
- Show how to set generation options for named and preconfigured Inspect models, verify the recorded values and interpret older results.
- Explain how to score repeated generations with corpus BLEU and identify pooled results.
- Explain preserved untracked logs, read-only inspection, deliberate recovery and the safeguards and limits of explicit cleanup.
- Explain project conflict handling, revision expectations, legacy metadata, lifecycle checks and the limits of metadata transactions.
- Explain generation source provenance, rerun and rescore behaviour, and refreshing evaluations whose saved source is missing or outdated.
- Explain how ROUGE, BLEU and BERTScore handle alternative answers and how to rescore saved generations (#56).
- Document the complete G-Eval integer-response contract, validation failures, cache migration and the remaining weighted-rating limitations.
- Document the intended perturbation tiers and their stored IDs in the meta-evaluation notebook.
- Describe QAGS's EvalSense-specific adaptation, failure behaviour and limitations in component docstrings and the Guide, alongside links to the original paper and EvalSense's own case study. Derive notebook column selections and labels from configured evaluator names.
- Describe metric provenance and migration. Keep historical logs, retain the lockfile and use frozen installation for the project environment. Recreate evaluators in a fresh process after changing packages. Model/tokenizer files, custom metric code, hardware and numerical nondeterminism still require separate controls; these pins do not guarantee bitwise-identical results.
- Document the BERTScore length policy and XLNet tokenizer constraints in the component docstrings.

  Existing cached results are not repaired or revalidated. Use a fresh project or a new evaluator name when applying this policy to previously scored data; with versioned components, also update their version. Preserve original logs as historical results. The pipeline records length-check failures instead of successful prefix-only scores.
- Explain how to trace a tabular summary row to its stored generation settings.
- Add result-management guidance, notebook cache notes and fingerprint field documentation.
- Add a worked example of positive and negative evaluator correlations to the meta-evaluation notebook.
- Restore correlation analyser argument documentation and consolidate pairing, count and label guidance in the API docstrings.
- Show generation IDs alongside model names in both score tables in the Experiments notebook.
- Document authentication setup and the configuration boundary. Existing files, logs and backups are not scrubbed: rotate any previously exposed credentials and handle those artifacts separately. Secrets embedded in arbitrary prompts, innocuous field values or custom provider logs remain the caller's responsibility.
- Clarify the scope of the meta-evaluation example in the README and documentation homepage.
- Distinguish intended perturbations from independently checked severity in meta-evaluation results and the example notebook. Document conditional uncertainty and sample-manifest requirements.

  Existing logs are unchanged. Update analyser calls to pass the planned `expected_tiers` and the correct tier direction. Review all exclusion counts and `ci_status`; old two-column tables and pooled averages are not directly comparable. The web UI requires the original tier IDs when loading meta-evaluation results. Independent severity review remains an external step; the analyser can require review flags but does not create or verify them.
- Document how to recheck older meta-evaluation rankings from the original evaluation logs.

#### QAGS migration

The public evaluator name remains `QAGS` to match the EvalSense demo paper.
The implementation adapts the original method: it generates questions from
both texts, supports ternary, exact-match and judge comparisons, and does not
perform the original answer-conditioned question filtering. Its documented
validation and deduplication changes affect which questions contribute to a
score. The internal protocol identifier `evalsense.qags-derived.v2` in score
metadata identifies this distinct implementation and does not rename the
public evaluator.

Keep prior logs as historical results. Even with unchanged public names, do
not pool prior QAGS scores with new scores as if they used the same protocol.
Use a new evaluator name, a fresh project, or an explicit version change for
new results, then rerun affected notebook cells. Existing notebook outputs are
not recomputed by this change. Prompts should request complete answers in the
documented formats; check failed evaluations alongside completed scores.
Retries and partial-result recovery remain a separate design decision.

### Miscellaneous
- Add a baseline correctness suite and CI matrix for numerical metrics, statistical analysis, cache reuse and judge failure handling. The test runner rejects empty and entirely skipped runs.

## v0.1.6

### Miscellaneous
- Updated local model cleanup to be compatible with the new vLLM instance management logic in Inspect AI.

## v0.1.5

### Miscellaneous
-  Move web UI dependencies to a separate `webui` extra.

## v0.1.4

### Breaking changes
- The API and the internal logic of dataset managers have been updated. The `priority` argument to the constructor is no longer used. Instead, all classes inheriting from `DatasetManager` should define a class-level `priority` attribute. Additionally, the file-based dataset managers, such as the built-in `AciBenchDatasetManager`, now preprocess all splits when retrieving the dataset. This is more expensive, but prevents issues with loading different splits.
- EvalSense no longer overrides `HF_HUB_CACHE` and `HF_XET_CACHE` according to `EVALSENSE_STORAGE_DIR` and does not expose `MODELS_PATH` as a constant. Instead, the standard HuggingFace directory is used for storing models. If you wish to change this directory, you can do so by setting the appropriate [environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) directly.

### Enhancements
- EvalSense now provides a web-based graphical user interface for experimenting with evaluation workflows. This can be accessed by running `evalsense webui`.
- EvalSense now supports meta-evaluation of different evaluation methods using `MetaResultAnalyser`.
- It is now possible to construct dataset managers using the `DatasetManager.create(...)` class method, which automatically instantiates the dataset manager associated with the passed dataset name. This is facilitated by an internal registry of dataset managers.
- A new `HuggingFaceDatasetManager` enables loading arbitrary datasets from Hugging Face Hub.

### Bug fixes
- Fix `method_filter_fun` behaviour in `MetricCorrelationAnalyser`.

## v0.1.3

### Breaking changes

- Make local model dependencies optional during package installation. If you are using EvalSense with local models, you should install `evalsense[all]` or `evalsense[local]` instead of `evalsense`.

## v0.1.2

Technical release: no user-facing changes.

## v0.1.1

Technical release: no user-facing changes.

## v0.1.0

Initial release.
