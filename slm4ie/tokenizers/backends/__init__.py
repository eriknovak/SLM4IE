"""Tokenizer backend implementations, keyed by name in `TOKENIZERS`."""

from slm4ie.tokenizers.backends.char_bpe import CharBpeTokenizer
from slm4ie.tokenizers.backends.hf_bpe import BpeTokenizer
from slm4ie.tokenizers.backends.hf_wordpiece import WordPieceTokenizer
from slm4ie.tokenizers.backends.morph_bpe import MorphBpeTokenizer
from slm4ie.tokenizers.backends.morph_piece import MorphPieceTokenizer
from slm4ie.tokenizers.backends.sp_unigram import UnigramTokenizer
from slm4ie.tokenizers.base import BaseTokenizer

#: Every tokenizer backend class, by the name the sweep config and artifacts use.
TOKENIZERS: dict[str, type[BaseTokenizer]] = {
    cls.name: cls
    for cls in (
        BpeTokenizer,
        CharBpeTokenizer,
        WordPieceTokenizer,
        UnigramTokenizer,
        MorphBpeTokenizer,
        MorphPieceTokenizer,
    )
}
