# Steno-Flow Exploration Plan

This document tracks the phased exploration plan for the steno-flow project. It is a living
document — revise it as we learn from each phase.

---

## Phase 1: Data Characterization

Understand the corpus before building anything.

### 1a: Parse and unify the exercise corpus
- Write a parser for the exercise file format (`'translation': STROKE/STROKE/...`)
- Strip the non-breaking space artifact (`␣`) from translations
- Produce a clean dataset of `(stroke_sequence, english)` pairs
- Split into train/validation/test sets (suggested: 80/10/10, stratified by file to ensure
  exercises from all theory stages are represented in each split)
- Note: the exercise corpus is ~95% transcribed from the Phoenix theory books and is
  proprietary — keep it and any derived artifacts (trained models) private

### 1b: Run dictionary over the exercises — DONE
- Implemented in `../dict-test`; found **38 divergences** across the ~10,660-entry corpus
- Divergence categories:
  1. **Spacing differences** — known bugs in the space-insertion logic in the Rust code
  2. **Untranslated format codes** — strokes producing `{~.}` and similar Plover meta-codes
     that the bbq-steno code does not handle
  3. **Number formatting strokes** — Phoenix entries for US phone numbers, SSNs, Roman
     numerals; these are rare in practice and can be done with manual punctuation
  4. **Corpus errors** — a few outright mistakes in the exercise translation text
  5. **Missing dictionary entries** — e.g., "Climbed" renders as "Clime -BD" because suffix
     combining requires an explicit entry; similarly "servings" → "serveings" (suffix
     spelling rule not implemented)
- Conclusion: the dictionary is a solid training signal; divergences are addressable before
  Phase 2

### 1c: Corpus cleanup (current focus)

Resolve the 38 divergences before using the corpus as ML training data.

- [ ] **Number formatting strokes**: remove phone-number and SSN stroke entries from corpus;
  evaluate whether Roman numeral strokes are worth keeping
- [ ] **Corpus translation errors**: fix outright mistakes in the English translation text
- [ ] **Untranslated format codes**: decide policy — likely exclude entries whose translation
  contains unresolved Plover meta-codes (`{~.}` etc.) from model training data
- [ ] **Punctuation/symbol strokes**: these are handled by explicit code in the firmware;
  consider whether to prune them from the corpus or keep them for model coverage
- [ ] **Missing dictionary entries**: add an explicit entry for "Climbed" (and audit for
  similar suffix-combining gaps)
- [ ] **Suffix spelling rules**: implement English suffix rules in Rust (regexes already
  sketched; RP2040 can't run a regex engine so rules must be compiled to explicit code).
  This fixes "serveings" and similar; also enables pruning large numbers of redundant
  suffix entries from the Phoenix dictionary once rules are in place.

### 1d: Corpus statistics
- Distribution of stroke sequence lengths (strokes per entry)
- Distribution of English output lengths (words/characters per entry)
- Vocabulary of steno strokes: how many unique strokes appear? How many appear rarely?
- Identify the most common suffixes (TPHAESZ, -Z, -G, -D, etc.) and prefixes
- Identify single-stroke phrases (briefs) vs. compositional entries

### Decision point
Complete corpus cleanup (1c) and statistics (1d) before proceeding. Revise tokenization
strategy if statistics reveal unexpected structure.

---

## Phase 2: Tokenization Experiments

Determine the best representation of steno input for a model.

### 2a: Stroke-level tokenization
- Treat each `/`-separated stroke as an atomic token
- Build vocabulary from corpus: unique strokes + special tokens (BOS, EOS, UNK)
- Measure vocabulary size and coverage

### 2b: BPE on steno strings
- Represent steno as strings (e.g., `STPH-BG`) with `/` as stroke separator
- Train BPE on the stroke-string corpus
- Inspect what subword units emerge: does it discover TPHAESZ (-ness), -BGS, TKPW-, etc.?
- Compare vocabulary sizes and coverage with stroke-level tokenization

### 2c: Key-decomposition tokenization
- Decompose each stroke into its constituent keys (left consonants, vowels, right consonants)
- This makes phonetic structure explicit at the cost of longer sequences
- May generalize better to completely unseen stroke combinations (proper nouns)

### Decision point
Choose a primary tokenization strategy for Phase 3. Stroke-level with BPE is the likely
starting point; key-decomposition is the fallback if generalization to novel strokes is poor.

---

## Phase 3: Steno → English Model

Build the decoding model first — it has cleaner training signal and is the primary use case.

### 3a: Baseline: dictionary lookup only
- Establish a baseline accuracy using the existing dictionary on the held-out test set
- Measure untranslate rate, error rate on the validation examples
- This is the floor the model needs to beat on known words and the ceiling to aspire to

### 3b: Small seq2seq model
- Architecture: encoder-decoder transformer with cross-attention
  - Encoder input: tokenized steno sequence
  - Decoder output: English word tokens (or character tokens — TBD)
  - Start small: 2-4 layers, 128-256 hidden dimensions
- Training data: exercise corpus (and optionally the full dictionary as additional signal)
- Evaluate on held-out test set: exact match, word error rate, character error rate
- Probe specifically on the failure cases identified in Phase 1b

### 3c: Probe generalization
- Test on proper nouns not in the training set (construct test cases)
- Test on novel word constructions (plausible but unseen stroke combinations)
- Measure: does the model produce phonetically reasonable output even when wrong?

### 3d: Hybrid: model + dictionary
- Define a confidence threshold or fallback mechanism
- When the model's output matches the dictionary, use the dictionary (exact, reliable)
- When the stroke sequence is unknown to the dictionary, use the model
- Measure: what fraction of real-world inputs fall into each category?

### Decision point
Evaluate whether the model meaningfully improves on failure cases before investing in
English→Steno.

---

## Phase 4: English → Steno Model

Build the encoding model, primarily for brief analysis and as a feedback loop.

### 4a: Define the training target
- The exercise corpus provides ground truth: for a given English phrase, here is how the
  user writes it in steno
- But coverage is limited — the exercises don't cover arbitrary English
- The dictionary provides broader coverage but is ambiguous (many valid stroke sequences)

### 4b: Constrained decoding
- The output stroke space is not arbitrary: each stroke must be a valid steno chord
- Implement constrained beam search that only generates valid stroke sequences
- This significantly reduces the model's effective output space

### 4c: Initial model
- Same seq2seq architecture as Phase 3, reversed direction
- Train on exercise corpus as primary signal, augmented with dictionary pairs
- Evaluate: for exercise entries, does the model produce the user's stroke sequence?
  (Exact match is a high bar; also measure edit distance and dictionary-equivalent match)

### 4d: Brief discovery
- Feed the model arbitrary English text (news articles, etc.)
- Compare model-generated strokes to dictionary lookup strokes
- Where the model produces shorter sequences, flag as candidate briefs for human review
- This is a low-cost way to discover brief opportunities without manual effort

### Decision point
Assess whether English→Steno quality is sufficient to build a useful feedback loop.

---

## Phase 5: Feedback Loop and Iteration

Grow the training corpus and refine the models.

### 5a: Design the feedback tool
- Present the user with English text
- Show the model's predicted stroke sequence alongside the dictionary lookup
- User responses: agree with model / write it differently / don't know
- Record all three outcomes: agreed examples strengthen the model, disagreements become new
  training pairs, unknowns reveal gaps in the exercise corpus

### 5b: Corpus selection strategy
- What English text to present? Goals: broad phonetic coverage, practical vocabulary
- Candidates: news articles, common word lists, sentences generated from common n-grams
- Start with text that exercises known weak areas from Phase 3c/4c evaluation

### 5c: Iterate
- Retrain with expanded corpus after each feedback session
- Track improvement curves on the held-out test set
- Watch for overfitting to the user's idiosyncratic style at the expense of generalization

---

## Phase 6: Deployment

Shape the final system based on what we learned.

### Options (to be determined by Phase 3/4 outcomes)
- **Host-side model**: runs on laptop, communicates with keyboard firmware via the existing
  minder protocol; keyboard dictionary serves as offline fallback
- **Dictionary extension**: use the model to generate entries for novel words, encode them
  into the NFA format, deploy as an extended dictionary on-device
- **Hybrid on-device**: if a future keyboard has CPU+NPU, run the model on-device

### Size targets
- Goal: inference fast enough for real-time typing on a laptop without dominating CPU
- A well-optimized seq2seq model in the millions-of-parameters range should meet this
- Quantization and ONNX export are available tools if needed

---

## Open Questions (to revisit as we go)

1. **Tokenization**: whole strokes vs. BPE vs. key-decomposition — to be settled in Phase 2
2. **One model or two**: start with two separate models; revisit shared encoder if useful
3. **Punctuation/symbol strokes**: keep out of model (handled by explicit code) for now
4. **Training data augmentation**: can the full 160k-entry dictionary augment the 10k
   exercises without introducing too much noise from ambiguous entries?
5. **Output token space for English**: word-level tokens (smaller sequence, limited vocab)
   vs. character-level (handles any word, longer sequences) vs. BPE on English side
