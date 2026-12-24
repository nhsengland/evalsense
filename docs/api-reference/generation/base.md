# :octicons-ai-model-16: Generation

::: evalsense.generation

## Generation settings

Pass a model name when you want EvalSense to apply generation settings. If you
already have an Inspect model, configure it when you construct it. For example,
both configurations below use a temperature of zero and a 64-token limit.

```python
import json

from inspect_ai.model import GenerateConfig, get_model
from evalsense.generation import ModelConfig

named = ModelConfig(
    "mockllm/model", generation_args={"temperature": 0.0, "max_tokens": 64}
)
model = get_model(
    "mockllm/model",
    config=GenerateConfig(temperature=0.0, max_tokens=64),
    memoize=False,
)
supplied = ModelConfig(model)
assert json.loads(supplied.record.generation_args_json) == json.loads(
    named.record.generation_args_json
)
```

For a supplied model, you can repeat any subset of its settings in
`generation_args` to check them. For example, `ModelConfig(model, generation_args={"temperature": 0.9})`
raises `ValueError` because the model above uses `0.0`. EvalSense leaves the
instance unchanged. The record includes configured values even when omitted
from the check. Unset values and the concurrency limit (`max_connections`) are
excluded from the recorded generation settings.

### Reusing existing projects

Older records for supplied models may show requested settings that Inspect
never used. Check the original Inspect logs before comparing older results.
The next run regenerates outputs for supplied generators and recomputes
scores for supplied judges. Changing only the judge leaves the generation
available for reuse. Models passed by name keep their existing cache keys.

## Authentication

Configure authentication through the provider's environment variables or credential
chain. Keep `ModelConfig` arguments public; do not paste credentials into the web UI.
See [Inspect's provider setup](https://inspect.aisi.org.uk/providers.html).

`ModelConfig` documents the supported public values and header allowlist. These
checks do not scrub existing files or detect secrets hidden in arbitrary text.
For previously exposed keys and artifacts, follow the migration note in the changelog.
