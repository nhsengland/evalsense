# :material-magnify: Evaluators

::: evalsense.evaluation.evaluators

## Ternary QAGS scores

QAGS asks the same questions about the prediction and the reference. Each
retained question has equal weight within a sample. Both "yes" and "no" are
definite answers. A pair of definite answers matches when the two labels
agree, including when both say "no".

| Score | Numerator | Denominator |
| --- | --- | --- |
| Coverage | Matching definite pairs | Definite reference answers |
| Groundedness | Matching definite pairs | Definite prediction answers |
| Accuracy | All matching pairs, including unknown/unknown | All retained questions |

An unanswered question on the prediction side reduces coverage if the reference
has a definite answer. An unsupported detail in the prediction can reduce
groundedness in the opposite direction. A contradiction reduces both scores.
A ratio with no definite answers on its denominator side returns zero.
An empty question set or a malformed answer raises `QagsValidationError`.

For example, suppose both texts say the door is closed and only the prediction
says the light is on. Assume the following answers.

| Question | Prediction | Reference |
| --- | --- | --- |
| Is the door open? | No | No |
| Is the light on? | Yes | Unknown |
| Is the gate locked? | Unknown | Unknown |

Coverage is 1/1, groundedness is 1/2 and accuracy is 2/3. Asking "Is the door
closed?" instead gives two yes answers and leaves all three scores unchanged.
This assumes consistent answers from the model. Changing the wording can still
affect the questions or answers it generates.

### Rescoring ternary evaluations

Check `evaluation_protocol` in the score metadata. Earlier ternary scores
counted only matching yes answers for coverage and groundedness. Keep those
scores separate from `evalsense.qags-derived.v3` results.

Recreate the evaluator with `get_qags_evaluator` and call `pipeline.evaluate()`
on the saved generations. The new ternary cache key triggers fresh QAGS model
calls without regenerating the text being evaluated. If you wrap a scorer in a
custom evaluator, update its explicit cache version. Exact and judge modes
retain the previous protocol.

## Corpus BLEU across repeated generations

The default `get_bleu_evaluator()` computes unsmoothed sentence BLEU-4 for
each generation. For `BLEU (corpus)`, each sample and epoch contributes its
own prediction and reference. The backend sums clipped n-gram counts and
totals across these pairs, then applies one corpus brevity penalty. A repeated
prediction counts once for each epoch in which it occurs.

For example, take the reference `one two three four` and two predictions.

| Prediction | Sentence BLEU-4 |
| --- | ---: |
| `one two three four` | 1 |
| `one two` | 0 |

The second prediction has no four-grams. The mean sentence score is 0.5.
Every observed n-gram in the pooled corpus matches. The six predicted
tokens and eight reference tokens give a corpus score of
`exp(1 - 8/6)`, about 0.7165, in either order. Averaging per-epoch BLEU
scores would answer a different question.

### Scoring with the pipeline

The pipeline selects `bleu_epochs` automatically for repeated generations.
It retains each sample's mean sentence score in the reduction and all the
texts needed to compute corpus BLEU. Each observed sample ID must have one
successful generation for every epoch from 1 through the configured count.
If the count is absent, the largest observed epoch defines the expected range.
This check cannot detect a sample missing from the log entirely.

The scoring options take precedence over the generation log's reducer.
For repeated corpus BLEU, use the default, `"mean"` or `"bleu_epochs"`.
Other reducers and combinations of reducers cause an evaluation error.
Single-epoch scoring retains its original options. To compute a mean of
sentence scores instead, pass `metrics=[mean()]` from `inspect_ai.scorer`
to `get_bleu_evaluator`. Custom metrics keep their own reduction settings.

### Scoring an Inspect log directly

Given a generation log named `log`, use the evaluator's options to check
epoch coverage and select the reducer before scoring.

```python
from inspect_ai import score
from evalsense.evaluation.evaluators import get_bleu_evaluator

evaluator = get_bleu_evaluator()
options = evaluator.score_options(log, {})
scored = score(log, evaluator.scorer, action="overwrite", **options)
metric = scored.results.scores[0].metrics["BLEU (corpus)"]
print(metric.value, metric.params)
```

For a complete repeated log, you can also pass `epochs_reducer=bleu_epochs()`
from `evalsense.evaluation.evaluators` directly to `score`. This skips the
pipeline's log coverage check. Use this reducer with the BLEU scorer alone.
Inspect's ordinary numeric reducers can discard text from later generations.
If that happens, rescore the original generations with the BLEU reducer.

See [Result management](../../result-management.md#corpus-bleu-results)
for identifying pooled results and rescoring historical runs.

## G-Eval rating responses

EvalSense requires one complete non-negative decimal integer in the configured
rating range. Outer whitespace is allowed. Sampled ratings also accept leading
zeroes; weighted ratings require canonical labels such as `8`, without zero
padding. Fractions, decimals, signs, JSON or Markdown wrappers, and explanatory
text are rejected.
For a 1–10 scale, `8` is valid; `0/10`, `-3`, `8.5` and
`Rating scale 1 to 10. Final rating 9` all raise `ValueError`.

The endpoints must be non-negative integers with `min_score <= max_score`.
Normalisation also requires `min_score < max_score`. For sampled ratings,
normalisation uses `(rating - min_score) / (max_score - min_score)`; on a 1–10
scale, 1 becomes 0, 10 becomes 1, and 8 becomes 7/9. With `normalise=False`, the
validated integer is returned unchanged.

For example, configure a sampled-rating evaluator as follows. The mock model
name is an offline placeholder; select the intended judge provider for a real run.

```python
from evalsense.evaluation.evaluators import get_g_eval_evaluator
from evalsense.generation import ModelConfig

evaluator = get_g_eval_evaluator(
    prompt_template=(
        "Rate the candidate from 1 to 10. Return only the integer, "
        "without a denominator, sign or explanation. Candidate: {prediction}"
    ),
    model_config=ModelConfig("mockllm/judge"),
    min_score=1,
    max_score=10,
    logprobs=False,
)
```

The complete response is checked before optional log-probability weighting.
Direct scorer calls raise `ValueError` for invalid responses; the pipeline records
an evaluation error. No automatic format-repair retry is added.

### Probability-weighted ratings

With `logprobs=True` (the default), EvalSense requests one output token and one
completion, overriding any larger limits in the model configuration. Each allowed
rating must appear as a complete canonical integer token in that token's returned
`top_logprobs`. The sampled token must match the complete response and its reported
probability. Token whitespace and one leading `▁` marker are supported; leading
zeroes, repeated identical tokens and invalid probability mass are rejected.

`top_logprobs` must be a positive integer at least as large as the number of ratings
on the scale. For 1–10, request at least 10 alternatives. This is a necessary
budget, not a guarantee: non-rating tokens may occupy the returned slots, and the
provider may return fewer alternatives or impose its own limit.

Missing ratings, missing log probabilities and multi-token responses fail clearly.
Where supported, increase `top_logprobs` to include omitted low-probability ratings.
Choose a smaller scale with suitable token labels, or explicitly set
`logprobs=False` to use sampled integer ratings. EvalSense never silently switches
from weighted scoring to a sampled rating. Providers that cannot produce this
one-token evidence cannot use the weighted mode.

For each allowed rating, EvalSense adds the probabilities of its valid reported
token spellings and normalises by their combined mass. The score is the conditional
mean over those reported valid rating tokens. Top-k truncation can omit other token
spellings, so this remains an approximation. It does not estimate probabilities of
arbitrary complete responses or multiply probabilities along multi-token labels.

For example, suppose a 1–10 scale has the following complete token evidence:

| Rating | Reported probability |
| --- | ---: |
| 1 through 8, each explicitly present | 0 |
| 9 | 0.30 |
| 10 | 0.70 |

The raw weighted score is `9 × 0.30 + 10 × 0.70 = 9.7`. Normalisation gives
`(9.7 - 1) / 9`, approximately `0.9667`. If the judge instead represents `10` as
`"1", "0"`, its first-token probability is not evidence for the complete rating
`10`. The missing complete token causes an error; EvalSense does not report the
incorrect prefix calculation `9 × 0.30 + 1 × 0.70 = 3.4`.

Successful scores retain `raw_score`, `output_text`, `prompt` and `score_format`,
plus the following estimator metadata in the saved Inspect log:

| Field | Meaning |
| --- | --- |
| `estimator` | `weighted_rating_tokens` or `sampled_rating`, according to the mode actually used. |
| `estimator_format` | `evalsense.g-eval.estimator.v1` for both scoring modes. |
| `weighting_policy` | `evalsense.g-eval.single-token.v1` for weighted scores. |
| `rating_probabilities` | Normalised probabilities keyed by rating strings, for weighted scores. |
| `rating_probability_mass` | The total reported valid-token probability mass before normalisation, for weighted scores. |

This evidence survives reopening JSON and `.eval` logs. Failed weighted attempts
remain evaluation errors and do not become successful point scores. Valid response
syntax and valid probability evidence do not establish the accuracy of the judge.

### Existing scores

`get_g_eval_evaluator` includes the `evalsense.g-eval.integer.v1` format marker
in its evaluation-cache identity and successful score metadata. Both scoring modes
also include the `evalsense.g-eval.estimator.v1` estimator-format marker, so earlier
scores without estimator evidence are re-scored. Weighted evaluators additionally
include the `evalsense.g-eval.single-token.v1` weighting policy in their cache
identity. Matching generated outputs remain reusable, and historical logs remain
readable.

Stored logs are not edited or revalidated. Re-score affected evaluations and keep
the historical logs separately when comparing results. Code that constructs a
custom `Evaluator` around a scorer factory must update its explicit evaluator
version when changing its policy.


## Alternative reference answers

When a sample has several acceptable answers, supply a list of strings as its
Inspect target. Keep each answer intact. For example, a prediction of
`blue` matches the second answer in `["red", "blue"]`. A prediction of
`redblue` matches neither answer.

The same input works with the built-in calculators.

```python
from evalsense.evaluation.evaluators import RougeScoreCalculator

score = RougeScoreCalculator().calculate(
    prediction="blue", reference=["red", "blue"]
)
assert score.value == {"ROUGE-1": 1.0, "ROUGE-2": 0.0, "ROUGE-L": 1.0}
```

A one-word answer has no bigrams, so its ROUGE-2 score is zero. Each metric
uses its own rule for combining evidence from the accepted answers.

- **ROUGE** takes the highest F-measure for each variant independently.
- **BLEU** clips each n-gram count to the highest count in any one answer.
  The pinned backend uses the shortest tokenised answer for the brevity
  penalty. Sentence and corpus BLEU keep one prediction per observation,
  regardless of how many answers it has. Unsmoothed BLEU-4 is zero for a
  prediction shorter than four tokens, even for an exact match.
- **BERTScore** takes the highest precision, recall and F1 independently.
  The prediction and each answer must fit the model's context separately.
  If any answer exceeds the limit, the whole sample fails.

A single string still represents one answer. An empty list, a non-string
entry or a blank alternative in a group of answers raises a validation error.
Keep the list intact in any custom sample mapper. Once references have been
joined into one string, the evaluator cannot recover the boundaries.

### Rescoring existing generations

Earlier versions could join multiple answers into a single string before
scoring. Recreate the evaluator and run `pipeline.evaluate()` on the saved
generations. The new reference policy changes the evaluation cache key.
If the generation log itself has already lost the alternatives, correct the
sample mapping and regenerate it first. Keep earlier scores separate when
comparing results.

## BERTScore IDF weighting

`BertScoreCalculator` and `get_bertscore_evaluator` score one sample at a
time. They support only `idf=False`, which is already the default.
Requests for automatic IDF or precomputed IDF dictionaries raise `ValueError`
before loading the metric. Changing a calculator's `idf` attribute is also
validated before scoring; weighting is never silently disabled.

BERTScore estimates inverse document frequency from a reference corpus. With one
reference, every token in it appears in every document, so its smoothed IDF is
zero. These weights cannot be normalised into a valid weighted score.
Alternative answers for a single sample do not supply corpus-wide weights.
Increasing `batch_size` only changes embedding batches.

The Hugging Face Evaluate BERTScore wrapper also treats a non-empty `idf`
dictionary as an instruction to fit weights from the supplied references rather
than using it as fixed token weights. Accepting a dictionary through this wrapper
would therefore retain the same problem. Empty dictionaries are rejected too;
they must not silently select unweighted scoring.

For corpus-weighted scoring, use the native `bert_score.BERTScorer` with
`idf=True` and an explicitly chosen `idf_sents` reference corpus, or the native
`bert_score.score` function with a precomputed dictionary. Keep the corpus and
weights fixed across comparisons, and use token IDs from the matching tokenizer.
A corpus-aware EvalSense integration is not implemented by this change.

The default unweighted scores, component names and hash metadata are unchanged.
Previously stored weighted results are not repaired or revalidated; retain their
provenance and do not compare them as though they were corpus-weighted BERTScore.
To rerun without IDF, construct a new evaluator with `idf=False` and a new name
so that old name-based evaluation caches are not reused.

References:

- [BERTScore authors' guidance on IDF and small reference sets](https://github.com/Tiiiger/bert_score#practical-tips)
- [Evaluate's BERTScore implementation](https://huggingface.co/spaces/evaluate-metric/bertscore/blob/b0f3cfd/bertscore.py)
