"""Convert lexicon downloads into the tokenizer-quality datasets under `lexicons/`.

* `config.py` — `configs/data/lexicons.yaml` loaded into `LexiconsConfig`.
* `run.py` — `convert_lexicons`, one gzipped JSONL per dataset.
* `converters/` — the backend registry, one module per lexicon (`sloleks`, `sloleks_relations`).
"""
