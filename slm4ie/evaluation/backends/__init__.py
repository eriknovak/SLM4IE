"""Chat backends for the zero-shot NER benchmark, keyed by name in `BACKENDS`.

Build one with `BACKENDS[name](model, **options)`; the interface and the shared
helpers live in `slm4ie.evaluation.backends.base`.
"""

from slm4ie.evaluation.backends.base import ChatBackend
from slm4ie.evaluation.backends.claude import ClaudeBackend
from slm4ie.evaluation.backends.vllm import VllmBackend

#: Every chat backend class, by the name `--backend` and the model list use.
BACKENDS: dict[str, type[ChatBackend]] = {"claude": ClaudeBackend, "vllm": VllmBackend}
