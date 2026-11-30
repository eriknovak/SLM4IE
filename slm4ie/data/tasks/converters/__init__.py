"""Task-family converter backends.

Importing this package registers every converter with the run loop's registry
through the `@register_converter` decorator. Import it for its side effects
before calling `slm4ie.data.tasks.run.get_converter`.
"""

from slm4ie.data.tasks.converters import (  # noqa: F401
    belebele,
    conllu,
    pos,
    senticoref,
    sentiment,
    sentinews_keyphrase,
    si_nli,
    sib200,
    slorel,
    spans,
    squad2_sl,
    superglue,
)
