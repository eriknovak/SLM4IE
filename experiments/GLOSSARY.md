# Glossary

Terms and abbreviations the records use that a reader arriving cold may not
know, and every metric they report. One line each, `- **Term** (alias, alias):
definition`; every list line under a heading is a term line, a definition
holds at most 40 words, and a name or alias belongs to one term only.
`## Metrics` comes first and lists every metric. Each heading after it is a
term group this project names by what its terms cover; `## Other`, last,
holds the terms no group takes. A new term goes to the group it fits, else to
Other; when Other gathers several related terms, give them a group of their
own. The report's Glossary page lists every term A–Z with a filter link per
group and a filter box, and the build names any abbreviation a record uses
that no name or alias covers. Extend the list whenever a finding introduces a
term; never remove one a record still uses.

The repository's own vocabulary — tier, stage, entry, slug, backend and the rest
— lives in [CONTEXT.md](../CONTEXT.md) instead.

## Metrics

- **Precision**: of the items the system returned, the share that are correct. 1 means nothing wrong was returned.
- **Recall**: of the correct items, the share the system returned. 1 means nothing was missed.
- **F1** (F1 score): harmonic mean of precision and recall; 1 is perfect, 0 means nothing right. Macro F1 averages F1 over classes or units with equal weight; micro F1 pools all decisions first.
- **Macro-F1**: the F1 score computed per class and averaged with equal weight per class, so a rare class such as medical counts as much as a frequent one.
- **Strict span F1** (span-and-label F1, strict F1): F1 over named-entity mentions where a predicted mention counts as correct only if its start, end and label all equal a gold mention's; micro over all mentions unless macro is named.
- **F1 point** (point, points): one hundredth of F1, so a gap of 5 points is 0.05; scores in the records are often written as F1 × 100.
- **Partial-overlap span F1** (partial-overlap F1): span F1 where a predicted mention counts as correct when it shares at least one character with a gold mention of the same label; the gap to strict F1 is the share lost to boundary errors.
- **Relaxed span F1** (relaxed F1): span F1 where a predicted mention counts as correct when it contains a gold mention of the same label; it forgives a mention drawn too wide but not one drawn too narrow.
- **Peak inference memory** (peak GPU memory): the most GPU memory a model allocates while predicting, weights included; for a GLiNER model, measured in float32 over every validation and test split.
- **Documents per second** (throughput): documents predicted per second of the model's own inference calls, leaving out loading, tokenisation checks and scoring.
- **Miss rate** (unparseable rate, missed window): the share of sentence windows whose answer could not be parsed against the required JSON schema, or timed out; such a window is scored as having no mentions.
- **Cut-off answer** (token cap): an answer that stopped at the 2,048-token output limit before its JSON closed, so it counts as a missed window.
- **Equivalence margin** (margin): the largest difference between two systems still read as no practical difference; equivalent when the whole confidence interval of the difference lies inside it, undecided when the interval crosses its edge.
- **Paired bootstrap**: a bootstrap that redraws the same scored documents for two systems at once and recomputes the difference between them on each draw, so the interval reflects only how the systems differ.
- **Two-level paired bootstrap** (seeded paired bootstrap): a paired bootstrap that redraws the test documents, then each system's training seeds within every redraw, so the interval of a difference holds both test-set and seed variance.
- **Precision@k** (P@k): precision over the top k ranked items only.
- **Recall@k** (R@k): the share of correct items found within the top k.
- **Accuracy**: the share of all decisions that are correct; misleading when classes are imbalanced.
- **Masked-token cross-entropy** (validation loss, MLM loss): the average negative log-probability a masked language model gives the true token at each masked position; lower is better, and its exponent is the perplexity. Values compare only between models that share a tokenizer and an evaluation set.
- **Masked-token accuracy**: the share of masked positions where the model's most probable token is the true one.
- **Masking rate**: the share of tokens hidden from a masked language model and predicted; ModernBERT trains at 30% and is evaluated at 15%.
- **Gradient norm** (L2 gradient norm): the length of the vector of all parameter gradients at one training step; a sudden rise signals an unstable run.
- **Cohen's κ** (κ, kappa): agreement between two raters beyond what chance would give; 1 is full agreement, 0 chance level, below 0 worse than chance.
- **Quadratic-weighted κ** (weighted kappa): Cohen's κ for an ordered scale such as 1-5, where a disagreement costs the square of its distance, so a one-point miss counts far less than a three-point one.
- **Wilson interval** (Wilson score interval): a confidence interval for a share that, unlike the textbook one, never runs below 0 or above 1, which matters for shares near either end.
- **Drop precision**: of the documents a curation stage dropped, the share judged bad text; high means the stage removes what it should.
- **Target precision**: of the documents a content filter dropped, the share judged to carry what it is built to catch: not Slovene (language filter), spam (spam filter), ill-formed text (quality filter), repeated furniture (repetition filter).
- **Residual bad rate**: of the documents a curation stage kept, the share judged bad text; what the stage failed to catch.
- **Kept win rate**: of the pairs of one kept and one dropped document from the same source and stage, the share where the judge prefers the kept one in both presentation orders.
- **Order disagreement**: the share of pairs whose answer changes when the two documents swap places; it measures the judge's position bias.
- **Side-with-judge share**: of the cases where the judge and the pipeline conflict, the share where a person labelling blind agrees with the judge.
- **Twin match rate**: of a dedup stage's dropped documents, the share whose content survives in the finished corpus as another copy — byte-identical for exact dedup, sharing at least half its three-sentence windows for sentence dedup.
- **Window coverage**: the share of a document's three-sentence windows that another document also contains.
- **Retention**: the share of a source's converted documents that reach the finished corpus.
- **Type-token ratio** (TTR): distinct tokens divided by tokens; it falls as a sample grows, so it is only compared at one fixed token budget.
- **Out-of-vocabulary rate** (OOV rate): the share of alphabetic tokens a lexicon does not list; names, foreign words, code and encoding damage all count as out of vocabulary.
- **CPU hours**: processor time a step consumed, summed over its tasks; comparable between steps and machines.
- **Wall hours** (wall clock): elapsed time a step took on the machine that ran it, at the worker count it was given.
- **Agresti–Coull interval** (Agresti–Coull adjustment): a normal-approximation confidence interval for a share that adds about two successes and two failures, so a share of 0 or 1 still gets a width; summed over independent shares, it bounds a total like bad text gained.
- **Share needed**: the target divided by the count: the lowest share of a count that must truly belong to its domain for the count to stay above the target. Above 1, the count falls short even if every item is right.
- **Kendall's τ** (Kendall, Kendall tau, rank agreement): agreement between two rankings of the same items, the share of item pairs ordered alike minus the share ordered oppositely; 1 is the same order, 0 unrelated, −1 reversed.
- **Bootstrap** (bootstrap interval): a confidence interval found by redrawing the scored items with replacement many times and recomputing the statistic on each draw; the interval spans the middle 95% of those values.
- **Morpheme-boundary F1** (morph boundary F1, MorphScore): F1 of the cuts a tokenizer makes inside a word against the cuts a morphological gold makes there, pooled over all scored forms.
- **Morph-Edit-Distance**: the number of token insertions, deletions and substitutions that turn a word's tokens into its gold morphemes, averaged over forms; lower is closer to the gold.
- **Morph-Consistency**: F1 of whether two words sharing a gold morpheme also share a token, over sampled word pairs; high means a morpheme keeps one token everywhere. Pairs are capped at 200 per morpheme, so the many stems outweigh the few endings.
- **Fertility**: tokens per word over a held-out text sample; 1 means every word is one token, and higher means words are cut into more pieces.
- **Compression** (characters per token, bytes per token, tokens per byte): how much text one token covers on a held-out sample; higher means shorter token sequences.
- **Rényi efficiency**: Rényi entropy of the token frequencies (order 2.5) divided by its maximum for the vocabulary size; it is high when tokens are used evenly, low when a few tokens dominate.
- **Quarter rule** (levelled off, still improving, no early gain): the vocabulary sweep's levelling rule. A metric has levelled off when its 64k-to-128k gain is under a quarter of its 16k-to-32k gain; it falls when that late gain is negative; no early gain, no rule.
- **Stem integrity**: the share of lexicon forms whose stem is exactly one token, cut off from the ending when the form has one; a token reaching into the ending, or a cut inside the stem, scores 0.
- **Ending integrity**: of the lexicon forms with an ending, the share whose ending is exactly one token, starting at a token boundary with none inside it.
- **Paradigm consistency**: per lexeme, the share of its forms whose stem is cut into the same tokens as its most common cut, averaged over lexemes with two or more forms; a token reaching into the ending changes the cut.
- **Tokens per form**: the number of tokens a tokenizer cuts a lexicon form into, averaged over distinct forms; unlike fertility it counts each form once, however often it occurs in text.
- **Frequency-weighted boundary F1** (weighted boundary F1): morpheme-boundary F1 with each form's boundary counts multiplied by its count in the evaluation sample plus one, so the cuts of frequent forms weigh more.
- **Seen-minus-unseen gap**: boundary F1 on held-out lexemes with some form in the tokenizers' training sample, minus boundary F1 on lexemes with none there, both reweighted to one word-class mix.
- **Tied comparison** (boundary-F1 tie): two tokenizers whose difference in morpheme-boundary F1 has a paired 95% bootstrap interval inside ±0.005 F1, too small a gap to change which one a study picks.
- **Cut alike** (merged tokenizers): two tokenizers whose token boundaries fall at the same places on at least 99.9% of the manually checked held-out forms; they are compared as one.
- **Fixed-size τ**: Kendall's τ between two metrics counted only over pairs of tokenizers with the same vocabulary size, so it compares algorithms and ignores how a metric moves with size.
- **Kendall's τ-b** (τ-b): Kendall's τ corrected for tied values, used when two items can score alike on a metric.
- **Paired interval** (paired rule): the 95% bootstrap interval of the difference between two tokenizers, computed on the same lexeme resamples for both, so it is narrower than two separate intervals.
- **Scoping rule** (unpaired rule, scoping count): two tokenizers tied when their two separate 95% intervals overlap; the rule the experiment was planned with before the paired rule replaced it.
- **Adopted-subset reading**: a partial outcome in which the metrics whose clauses held are adopted and the rest are dropped.
- **Tokenizer sweep report**: the comparison report the shared tokenizer sweep writes for every tokenizer it trains, with each metric per tokenizer.
- **Off-source precision** (precision off the source, off-source read): a domain's precision read only on documents whose source carries a different label, so the classifier has to find the domain from the text rather than inherit it from the source.
- **Pass or fail** (pass/fail): the KPI-coverage verdict on one data target: pass when the count clears the target's bar under a counting rule (source or document labels, all sources or gated removed), else fail.

## Data sources

- **CJVT**: the Centre for Language Resources and Technologies of the University of Ljubljana, which maintains Sloleks.
- **Raw web crawl** (web crawl, web crawls): a source scraped from the open web with little editing — here c4, cc100, culturax, fineweb2, hplt, macocu_sl, classla_web_sl and finepdf. In the curation-thresholds experiment finepdf, a crawl of PDF documents, takes the curated-prose route.
- **Curated source**: a source assembled or edited by people for a purpose — here the parliamentary, medical, legal, scientific, news, wiki and reference corpora. In the curation-thresholds experiment the medical and academic ones take a route of their own.
- **Gated source**: a dataset whose licence restricts redistribution, so it is counted separately from what a public release could hold.
- **Access filter** (open, open+login, all): which datasets a total counts. `open` is what anyone can download, `open+login` adds what a registered user can, `all` adds gated and not-downloadable sources — what exists rather than what is reachable.
- **Provenance** (native, translated, generated): how a dataset's Slovene text came to exist. `native` is written in Slovene, `translated` is carried into Slovene from another language, `generated` is machine-written or automatically annotated.
- **Provenance class** (human-translated, machine-translated, synthetic, bilingual resource, mixed): the finer reading of a checked row. Human-translated means translated by people; machine-translated, by a translation system or language model; synthetic, written by a language model; bilingual resource, a dictionary or parallel corpus of unknown direction; mixed, several of these.
- **Machine translation** (MT): translating text automatically, with a dedicated system such as Google Translate or DeepL or with a language model prompted to translate.
- **Estimated tokens** (tokens_estimated): a reported word count multiplied by two, the working subword-tokens-per-word factor until the project tokenizer exists. Empty when the source reported no word count.
- **CLARIN.SI** (CLARIN, clarin.si): the Slovenian node of CLARIN, the European research infrastructure for language resources; the main publisher of Slovene corpora, which it addresses by `11356/<n>` handles.
- **LINDAT** (LINDAT/CLARIAH-CZ): the Czech CLARIN node, which re-publishes some Slovene holdings under `11234/<n>` handles.
- **ELG** (European Language Grid): an EU platform cataloguing language resources and services; for Slovene it largely mirrors CLARIN.SI rather than publishing its own.
- **PDF** (Portable Document Format): the page-layout file most Slovene journals and institutions publish articles and guidelines in. Its text has to be extracted before it can be counted, and a scanned PDF yields none.
- **OAI-PMH** (Open Archives Initiative Protocol for Metadata Harvesting): the standard interface journals and repositories expose for listing every record they hold, so a whole archive can be enumerated without scraping.
- **Instruction set** (instruction sets): prompt-and-answer pairs written, often by another model, to train a chat model to follow requests; machine output rather than native prose.
- **Download registry** (registry): the project's list of datasets it downloads and builds its corpus from, kept in `configs/data/datasets.yaml`.
- **Medical leaflet source** (medical source, povejmo_vemo_med): the one dataset in the download registry labelled medical, PoVeJMo-VeMo-Med 1.0, drug package leaflets from the Slovene central drug database; its release ships the same texts twice, so its converted count is about three times its distinct texts.
- **CC BY-SA** (CC, Creative Commons): the Creative Commons attribution, share-alike licence, under which a dataset may be reused and redistributed when its authors are credited and derived data carries the same licence.

## Curation

- **Curation pipeline**: the eight stages that turn extracted text into the pretraining corpus, in order convert, language, spam, quality, repetition, exact dedup, sentence dedup and statistics; the six from language to sentence dedup each keep or drop every document.
- **Content filter**: one of the four curation stages that judge a document's content — the language, spam, quality and repetition filters — as opposed to the two dedup stages, which remove copies.
- **Gopher heuristics** (Gopher-style, quality filter, repetition filter): the rule-based quality and repetition filters published with DeepMind's Gopher model — thresholds on document length, word length, symbol ratios and repeated n-grams, tuned on English web text.
- **Letter rule** (letter share): the Gopher quality rule that most words contain a letter, to catch tables of numbers and symbol junk; it drops a document when the share of its words containing a letter, the letter share, falls under 0.8.
- **Route** (curation route, raw-crawl route, curated-prose route, medical-and-academic route): a named set of content-filter settings shared by every source of one kind in the curation pipeline, so a web crawl and an edited corpus are filtered differently. Not the conversion routes, the three output trees that fork after extraction.
- **Fresh draw** (third draw): a stratified sample drawn after the settings were frozen, held back from tuning; the third draw is a later one from the loosened build, limited to the filters and sources whose settings changed.
- **Frozen build** (baseline build, loosened build): three builds. Baseline: the shared corpus rebuilt at main's pipeline settings, no per-source routes; frozen: the candidate corpus, its route settings frozen before the fresh draw; loosened: quality and repetition relaxed per route, built in its own folder.
- **Volume-weighted** (weighted by volume): a rate over several sources in which each source counts by the documents it holds in the build, not by how many of its documents were judged, so the rate describes the corpus rather than the average source.
- **Kept corpus** (kept documents): the documents that leave the repetition filter, the last content filter; the dedup stages that follow remove copies but judge no content, so a build's bad-text share is read there.
- **1:1 rate** (exchange rate): the rule that a filter is worth keeping on a source only where at least half of what it drops is bad text, so one bad document removed is worth one good document lost.
- **Exact dedup** (exact deduplication): the curation stage that drops every document whose text is byte-identical to one already kept, wherever in the corpus the copy sits.
- **Converted documents** (convert stage): a source's documents after the convert stage, before any filter runs; the starting count every retention and loss share is taken over.
- **Funnel** (source funnel, domain funnel): a source's or domain's document count after every curation stage in order, read to see at which stage text is lost.
- **NUL** (NUL character): the byte value zero, which never belongs in text; in the corpus it stands where a letter was lost upstream.

## Judging

- **LLM judge** (judge): a language model given a fixed rubric and asked to label documents, standing in for a human annotator once its agreement with one is measured.
- **Bad text** (lenient bar, strict bar): at the lenient bar, a document the judge scores coherence 2 or lower, labels garbage or boilerplate, or flags as adult or spam; the strict bar also counts coherence 3.
- **Coherence**: the rubric's 1-5 score of whether a document reads as connected, sensible text, from unreadable (1) to fluent, well-formed prose (5).
- **Boilerplate**: text furniture rather than written content — menus, footers, cookie notices, navigation, templated disclaimers.
- **Calibration set**: documents labelled by both a person and the judge, so their agreement is known before the judge's labels are used as evidence.
- **Adjudication set**: documents drawn where the judge and the pipeline flatly disagree, labelled by a person to settle which of the two is right.
- **Stratified sample**: a fixed number of documents from every source, stage and decision, so small sources are represented; its rates describe each cell, not the corpus as a whole.
- **Pairwise comparison**: the judge is shown two documents and asked which is better, or whether they tie; each pair is asked twice with the documents swapped.
- **Position bias**: a judge's tendency to prefer whichever document it is shown first (or second), regardless of content.
- **Agreement gate** (gate): the rule that a judge run's verdicts count as findings only when the judge agrees with the person on bad text at a Cohen's κ of at least 0.6 on the calibration set judged in that same run.

## KPI coverage

- **KPI** (KPI 2, KPI 3, KPI 4): a key performance indicator the ARIS proposal (Z2-70067) commits to: KPI 2, over 10,000 examples in each of at least two domains, medicine and science; KPI 3, over 5B tokens per language; KPI 4, over 500,000 tokens per domain.
- **Model KPIs** (KPI 5, KPI 7): the proposal's targets for the project's own models: KPI 5, peak memory within an 8–16 GB GPU; KPI 7, scores within 5–10% of frontier LLMs on Slovene extraction.
- **Unknown** (as a KPI verdict): the total falls short of the threshold but datasets in that domain reported no size, so the shortfall may be an absence of evidence rather than an absence of text.
- **Document-level domain** (document labels, document-level labels): the domain a classifier or judge assigns to one document from its own text, as opposed to the source label every document of a dataset inherits.
- **Lexicon scoring** (lexicon classifier): labelling a document by counting, per 1,000 words, its weighted hits on a word list per domain and taking the highest-scoring domain when it clears a threshold and leads the runner-up by a margin.
- **Source gap**: a shortfall against a target in a domain that never had the material before curation, so only new sources can close it.
- **Curation loss**: a shortfall against a target in a domain that had the material before curation and lost it at a named filter stage.
- **Source label** (source labels): the domain every document of a dataset inherits from the dataset's entry in the download registry, as opposed to a document-level domain read from the text.
- **Data target** (examples target, token target, corpus target): the three KPI thresholds as pass-or-fail bars: 10,000 documents per domain (examples target), 500,000 estimated tokens per domain (token target), 5B estimated tokens per language (corpus target); for science and medicine they give the four KPI-coverage bars H1 to H4.
- **Judged gold** (gold, tune side, test side): the curation-quality judge's sample of documents with the domain the judge assigned each, halved into a tune side for picking a classifier's settings and a test side read once to pass or fail it.
- **Classifier gate** (quality gate): the rule that a domain classifier's labels count only when its test-side macro-F1 is at least 0.7 and its off-source medical precision at least 0.8.
- **Log-odds** (log-odds ratio): the logarithm of how many times more often a word occurs in one domain's documents than in the others', used to rank the words most distinctive of a domain.
- **TF-IDF** (tfidf): term frequency times inverse document frequency; a word or character n-gram's count in a document, discounted by how many documents carry it, so n-grams that occur everywhere weigh little.
- **Regularisation** (C, regularisation strength): a penalty on large weights in a fitted model that keeps it from memorising the training documents; C is the inverse strength, so a smaller C regularises more.
- **Logistic regression**: a linear classifier that turns a weighted sum of features into a probability per class; with class weights, every class counts the same whatever its size.
- **Sentence encoder** (embeddings, multilingual-e5-small): a neural model that turns a text into one fixed-length vector so that texts about the same thing lie close; multilingual-e5-small is the small multilingual encoder tried here.

## Information extraction

- **NER** (named-entity recognition): labelling spans of text with the kind of entity they name — a person, a place, a drug, a diagnosis. One of the information-extraction tasks the project targets.
- **Entity span** (span, IE spans, extraction spans): a named entity's character range and label, `[start, end, label]`, `end` exclusive; labels such as `PER`, `LOC`, `ORG`, `MISC` or `DERIV-PER` (derived from a person's name). Decoded from IOB tags: `B-` opens, `I-` continues, `O` is outside.
- **Entity labels** (PER, LOC, ORG, MISC, DERIV-PER, EVT, PRO): the named-entity classes of the test sets: persons, locations, organisations, other names, adjectives derived from person names, events and products; SlavicNER has events and products in place of the other two.
- **Fine-tuning**: further training of a pretrained model on labelled examples of the target task.
- **IE** (information extraction): pulling structured facts — entities, relations, attributes — out of running text. The project's target task family.
- **KAS-term**: a terminology-identification dataset built from KAS, the corpus of Slovene academic theses, with the spans of technical terms marked in each text.
- **HUMADEX**: a medical named-entity dataset machine-translated into Slovene, with entity spans; large, but not native Slovene text.
- **Sentence window** (window): consecutive sentences of one document packed up to a character limit and sent to a model as one prompt; a document's mentions are the union over its windows.
- **Janes-Tag** (Janes-Tag 3.0): a CLARIN.SI corpus of Slovene tweets, forum posts and comments with named entities marked, the project's non-standard, user-written NER test set.
- **SlavicNER** (BSNLP): the named-entity corpus of the BSNLP 2017–2023 shared tasks, news articles grouped by topic in several Slavic languages; its Slovene part has been public on GitHub since 2017.
- **Download-gated** (gated test set): a test set served from a repository behind a download page rather than as plain files on the open web, which lowers the chance a model saw it in training. Not the licence sense of gated source.
- **GaMS** (GaMS 9B, GaMS3 12B, GaMS-1B): open LLMs trained further on Slovene text by the University of Ljubljana, the larger ones from Gemma base models and GaMS-1B from OPT.
- **Silver labels** (silver annotation, silver data): labels assigned by a model rather than a person, used to train a smaller model where human labels are too few.
- **SUK** (SUK 1.1): the Slovene training corpus SUK 1.1 from CLARIN.SI, which joins ssj500k, Ambiga, ElexisWSD and SentiCoref under one annotation scheme; `ner/suk` holds its documents outside ssj500k.
- **Zero-shot** (zero-shot prompting): doing a task with no labelled example of it; for an LLM, from instructions alone, and for a GLiNER model, after training on English Pile-NER only, with no Slovene labels.
- **Task registry entry** (entry): one dataset converted for one task, named `<task>/<dataset>` such as `ner/suk`, with its splits and its role; a held-out entry is never read for training.
- **Extractor**: the project's converter from one dataset's downloaded files to its plain text and annotations, the step before a task registry entry can be built.
- **SentiNews**: a CLARIN.SI corpus of Slovene news articles labelled for sentiment.
- **SuperGLUE-SL**: the Slovene translation of the SuperGLUE benchmark of reading-comprehension and inference tasks; its public test files carry no labels.
- **CLASSLA**: the Slovene and South Slavic language-processing pipeline from CLARIN.SI and the University of Ljubljana, whose NER work splits Janes-Tag by sentence.
- **SloBENCH**: the Slovene evaluation leaderboard from CJVT, which keeps its SUK test set hidden.
- **Frontier model** (frontier LLM): the largest and strongest commercial LLMs of the day, such as Claude, GPT and Gemini, reached only through their vendors' services.

## Tokenizers

- **Tokenizer**: the component that splits text into the subword units a language model reads; its vocabulary decides how many tokens a word becomes.
- **BPE** (byte-pair encoding, byte-level BPE): a tokenizer trained by repeatedly merging the most frequent adjacent pair of symbols into one token; byte-level BPE starts from the 256 byte values, so it can encode any string.
- **Character BPE** (charBPE, character-level BPE): BPE started from the characters of the training text rather than from bytes, so a character outside its alphabet becomes an unknown token.
- **WordPiece**: the tokenizer of BERT, which merges the symbol pair that most raises the likelihood of the training text and marks word-internal pieces with a prefix.
- **Unigram** (SentencePiece Unigram): a tokenizer that starts from a large candidate vocabulary and prunes the pieces whose removal least lowers the likelihood of the training text; a word's tokens are its most likely segmentation.
- **MorphBPE**: BPE whose training forbids merges across the morpheme boundaries of a morpheme table, so a token never straddles a morpheme; at inference it is standard BPE.
- **MorphPiece**: byte-level BPE applied after the words listed in a morpheme table are first split by the table.
- **Morpheme table** (morph table, morpheme lexicon): the list of words with their morpheme cuts that MorphBPE and MorphPiece read while training.
- **Tile** (tiles): a tokenizer tiles a form when the character spans of its tokens cover every character of the form.
- **Held-out lexeme** (held-out forms): a Sloleks lexeme kept out of the morpheme table that MorphBPE and MorphPiece train on; only its forms are scored, for every tokenizer, so no tokenizer was taught their cuts.
- **Evaluation sample**: the 200 MB sample of documents from the evaluation side of the 80/20 corpus split, disjoint from the 2 GB training sample the tokenizers learn from.
- **Unknown token** (`<unk>`): the token a tokenizer emits for a character its alphabet does not hold.
- **NFC**: Unicode normalisation form C, which composes an accented letter and its accent into one code point so that the same letter is counted once.

## Morphological gold

- **Sloleks**: the reference lexicon of Slovene word forms from CJVT; it checks whether a token is an ordinary Slovene word, and its 3.2 stem-ending split supplies the morphological gold.
- **Lexeme** (paradigm): a dictionary entry with its whole set of inflected forms; the paradigm is that set of forms.
- **Stem-ending split** (stem, ending): a cut of an inflected form into the part shared by its whole paradigm, the stem, and the part that carries case, number, person or gender, the ending.
- **Manual forms** (manually checked forms, automatic rows): in Sloleks 3.2, the forms of lexemes whose cuts the lexicon's authors checked by hand; the rest are generated by rules and called automatic.
- **Heuristic gold** (lemma-alignment gold, corrected heuristic): the project's own morphological gold, which cuts an inflected form where it first differs from its lemma, with rules for the usual stem changes.
- **Sloleks gold** (Sloleks 3.2 gold, Sloleks 3.2 split): the morphological gold cut from the Sloleks 3.2 stem-ending split, one cut per form.
- **SSJ** (ssj500k, UD Slovenian SSJ): the manually annotated Slovene reference corpus, with named-entity labels on part of it; its Universal Dependencies treebank supplies the MorphScore v2 Slovene items.
- **UD** (Universal Dependencies): a cross-lingual scheme of part-of-speech tags, morphological features and syntactic dependencies, with one annotated treebank per language.

## GLiNER models

- **GLiNER**: an extraction model that encodes a text together with the names of the labels wanted, then scores every short word span against every label, so it can extract labels it never trained on.
- **Backbone**: the pretrained language model a GLiNER model is built on, which encodes the text and the label names; the rest of the model is a small span-scoring head.
- **Encoder** (encoder backbone): a transformer that reads a whole text in both directions at once, such as BERT or XLM-R; GLiNER's original backbone family.
- **Decoder** (decoder backbone, decoder LLM): a transformer that reads text left to right to predict the next token, as generative LLMs do.
- **Streaming span model** (GLiNER decoder head, streaming span): the GLiNER library's architecture for a decoder backbone: label names and text go through the decoder in one pass, and a second small encoder reads the label names.
- **Negative label types** (negatives): label names prompted for a record that have no span in it, which teach GLiNER to predict none; the library draws them from the labels of the other records in the same forward pass.
- **Subtoken pooling** (first-subtoken pooling, last-subtoken pooling): how GLiNER turns a word's subword tokens into one word vector, here by taking the first or the last subtoken's hidden state.
- **Context layer** (word-context layer): an extra bidirectional layer, such as an LSTM or a transformer layer, over the word vectors before spans are scored, so each word sees the words after it.
- **Pile-NER** (pile-mistral-v0.1): an English training set of about 20,000 web passages with entity spans whose free-form label names a language model wrote; the training data of the public GLiNER models.
- **XLM-R** (XLM-RoBERTa, XLM-R base): a multilingual RoBERTa encoder pretrained by Meta on text in about 100 languages, Slovene among them.
- **mDeBERTa-v3** (mDeBERTa-v3-base): a multilingual DeBERTa encoder from Microsoft, the backbone of the public multilingual GLiNER.
- **mmBERT** (mmBERT-base): a multilingual ModernBERT-style encoder from Johns Hopkins University, pretrained on text in over 1,800 languages.
- **OPT** (Open Pre-trained Transformer): Meta's family of open decoder LLMs from 2022; GaMS-1B is an OPT model trained further on Slovene text.
- **Qwen3** (Qwen3-0.6B, Qwen3.5-0.8B): Alibaba's open decoder LLMs; the 0.6B and 0.8B models are the smallest, and Qwen3.5 mixes linear-attention layers into its stack.
- **Optuna** (TPE, median pruning): a hyperparameter search library; its TPE sampler proposes settings near those that scored well, and median pruning stops a trial whose score falls below the median of earlier trials at the same step.
- **Prediction threshold** (GLiNER threshold): the score a span must exceed for GLiNER to return it as an entity; 0.5 unless a run picks its own on validation; a model that scores spans lower returns fewer entities at higher precision.
- **Training seed** (seed): the number that fixes a run's random choices, such as weight initialisation and data order; reruns with other seeds show how much a score moves by chance.

## Experiment records

- **Clause** (diagnostic, measured): one prediction a record reads; a diagnostic clause explains a result without moving the verdict, and a measured one reports a quantity with its spread instead of testing a bar.
- **Decisive clause** (decisive, stands): a clause whose outcome sets the record's verdict; a decisive clause of an earlier round stands when a later round still relies on its result.
- **Outcome word** (carries the word): the one word a clause's reading or a verdict ends in, such as equivalent, undecided, answered or partial; the clause that carries the word sets the verdict's.
- **Round** (continue, pivot, conclude): one set of runs under one set of clauses; it closes with continue (more runs, same clauses), pivot (a new round with changed clauses) or conclude (the verdict).
- **Run tier** (tracked, scratch): a tracked run is one a record cites, launched from a committed snapshot of the code; a scratch run only tests the code and is never cited.
- **Factor kinds** (scientific factor, nuisance factor, fixed factor): a scientific factor is what an experiment compares; a nuisance factor is set well for each setup but not compared, such as tuned training settings; a fixed factor stays at one value.
- **Design review**: a check of a record's clauses and design by a reviewer who did not write them, before any tracked run.
- **Adoption candidate** (carries, stays out): a change to the project's shared code that a verdict suggests, naming the code it would carry over and what stays experiment-only; a separate task adopts it.
- **Pre-registration** (pre-registered at): fixing a round's clauses in a pushed commit before its first tracked run; the row gives that commit's hash.
- **Variant** (from): one setup a record compares; `from X` names the variant it differs from by the listed changes.
- **Overturn condition** (would overturn it): a finding's last Reading bullet, naming the result that would reverse the finding's claim.
- **Label strings**: the names of the entity types a GLiNER model is prompted with, such as person or location, one per type.
- **The user**: the researcher who owns an experiment and approves its design, each new round and its verdict.
- **ijs-black**: the project's shared GPU host, with RTX PRO 6000 GPUs, on which the GLiNER pilot experiment trained and scored its runs.

## Other

- **ModernBERT**: an encoder from AnswerDotAI (2024) with rotary positions, alternating local and global attention and unpadded batches; its base size has 22 layers and is trained with masked-token prediction at a 30% masking rate.
- **SloBERTa**: a RoBERTa-style encoder pretrained on Slovene text by CJVT; the strongest existing Slovene-only encoder the project compares against.
- **RTX PRO 6000** (NVIDIA, RTX): NVIDIA's Blackwell-generation workstation GPU with 96 GB of memory; the ModernBERT pilot trained on two of them.
- **Warmup**: the first stretch of training, where the learning rate rises from zero to its peak, here over 2 billion tokens.
- **Learning-rate decay** (decay): the last stretch of training, where the learning rate falls to zero, here linearly over the last 6.7 billion tokens.
- **Nat**: the unit of a cross-entropy computed with the natural logarithm.
- **q05, q50, q95** (q05, q50, q95): the 5th, 50th (median) and 95th percentiles of a distribution.
- **Grill** (grill round): a structured design interview that questions a plan one decision at a time; a history line's `Q15` names its fifteenth question.
- **SLING**: the Slovenian national supercomputing network, whose clusters the project can use for jobs that do not fit on one machine.
- **MLflow**: the experiment-tracking server the project logs every run to, with its parameters, metrics and output files.
- **Lineage run** (lineage): an MLflow run that trains or scores nothing and only records which data and code produced a set of outputs, keeping them as attached files.
- **JSONL** (JSON lines): a text file with one JSON object per line, the shape of every converted dataset in the project.
- **LLM** (large language model, LLMs): a neural language model trained on large text collections that answers a prompt with generated text; here both the hosted Claude models and the open-weight models run on a local GPU.
- **vLLM** (vllm-service): an open-source server for LLMs that batches requests on the GPU; the vllm-service is the project's local install of it.
- **Eager mode**: vLLM's mode that runs the model step by step without compiled GPU graphs; it uses less memory and runs slower.
- **Number format** (bf16, fp8, 4-bit, served precision): the format the weights are stored in: 16-bit brain floating point, 8-bit floating point or 4-bit integers; fewer bits take less GPU memory.
- **Gemma 4 E4B** (E4B): Gemma 4's small model named for about 4 billion effective parameters; it stores 7.9 billion, because its per-layer embeddings are kept unquantised beside the 4-bit weights.
- **xgrammar**: a library that restricts an LLM's decoding to tokens a JSON schema allows, so every answer it finishes parses.
- **Cache tokens** (fresh, cache-written, cache-read): Claude's three billed kinds of input token: read for the first time, stored for reuse, or read back from that store at a lower price.
- **QAT** (quantisation-aware training): training a model with its low-precision format simulated, so its 4-bit checkpoint loses less accuracy than one quantised afterwards.
- **KV cache** (KV, KV bytes per token): the stored attention keys and values of every token read so far, which grows with the prompt and answer and takes GPU memory beside the weights.
