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

### 1b': Mandatory stroke audit and correction tooling

Before cleaning the corpus for ML use, audit whether the exercise corpus itself reflects
the correct (canonical) strokes — particularly for mandatories, which must be written a
specific way in Phoenix theory. The steno-drill SRS database (`~/steno/steno-drill/learn.db`)
and exercise files (`phoenix/exercises/`) are the authoritative source of what
the user actually writes.

**Context**: the user may have learned some mandatory words with phonetically-valid but
non-canonical strokes (e.g., "month" written as PHUPBGT — phonetic with explicit -GT for
"-th" — vs. the mandatory PHUPBT). With SRS-based re-learning, corrections are relatively
low-cost: corrected entries are marked due immediately and resurface for drilling soon.
A parallel web-app reimplementation of steno-drill is in progress; tooling should work
at the file and SQLite level so it's compatible with both.

**Tooling to build** (Python scripts in `steno-flow/`, referencing steno-drill paths):

- [ ] **`audit-mandatories.py`**: cross-reference `phoenix/theory/mandatories.md` against the
  exercise corpus. For each mandatory word, find all exercise entries containing it,
  attempt word-to-stroke alignment (straightforward for single-word entries; flagged for
  manual review when ambiguous), and report divergences:
  `(word, canonical_stroke, found_stroke, exercise_file, entry)`.

- [ ] **`fix-stroke.py <old> <new>`**: replace a stroke component everywhere it appears.
  - Splits stroke sequences on `/`, replaces matching components, rejoins
  - Handles suffixed forms by prefix-matching (e.g. fixing PHUPBGT also catches PHUPBGTS)
  - Updates exercise files in `phoenix/exercises/` and both `learn` and `lesson` tables in the DB
  - SRS reset for affected `learn` entries: sets `next = now` so the entry surfaces
    for review soon; leaves `goods`, `interval`, and `factor` intact
  - Prints a dry-run diff and prompts for confirmation before writing

**Dependency**: `phoenix/theory/mandatories.md` must be expanded from Phoenix book notation to
canonical steno keys before the audit can compare strokes (G→TKPW, M→PH, etc. — see
CLAUDE.md for the full table). A small helper function handles this expansion.

**Output of this phase**: a corrected exercise corpus and SRS database where mandatory
strokes match the canonical Phoenix theory forms. This is a prerequisite for accurate
classification in 1d.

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

### 1d: Brief and Mandatory classification

Phoenix theory contains two classes of entries that deliberately *do not* follow the phonetic
rules: **Briefs** (arbitrary shorthand strokes chosen for speed) and **Mandatories** (required
theory strokes that override the normal rules, e.g. `-F` for "of", `T-` for "the"). Training
the model on these alongside phonetically-regular entries introduces conflicting signal and
hurts generalization.

**Strategy**: route these to a small exception dictionary (the NFA already handles them
perfectly) and exclude them from model training data.

**Classification approach**:
- The Phoenix theory reference lists are in `phoenix/theory/` (Tesseract OCR + manual review,
  partially reconciled against Textract — see 1e): mandatories (~95), contractions (~85),
  briefs (~250), phrases (~150), homonyms (~400 pairs — being hand-entered via exercise tool).
  These are the seed set for the exception dictionary.
- The exception list is ~1,000–1,500 strokes total — larger than originally estimated, but
  still very manageable for an NFA-based lookup.
- Entries *not* in any exception list are treated as phonetically-regular and used for training.
- Borderline cases (e.g. homonym base strokes — phonetically valid but conflict-resolution
  adds a non-phonetic suffix) should be handled by keeping the base stroke as regular and
  routing only the conflict-distinction variant to the exception dictionary.
- Note: book notation (G, M, N, etc.) must be expanded to canonical steno keys before
  comparison — see CLAUDE.md for the expansion table.

**Steps**:
- [ ] Build notation expander: book shorthand → canonical steno keys (G→TKPW, M→PH, etc.)
- [ ] Cross-reference expanded exception lists against the exercise corpus; tag each entry
  as: mandatory / contraction / brief / phrase / homonym-conflict / phonetic-regular
- [ ] Assess brief/phrase coverage: which ones appear in the corpus (user has learned them),
  which don't (user writes phonetically) — informs what belongs in the exception dictionary
- [ ] Verify that the NFA dictionary covers all tagged exception entries reliably
- [ ] Build a filtered corpus (phonetic-regular entries only) for model training; keep the
  full corpus for dictionary and SRS use

### 1e: Additional theory reference scanning

All 20 pages of `phoenix/Phoenix-non-phonetic.pdf` have been submitted to AWS Textract
(synchronous, TABLES mode). Results are in `phoenix/tmp/page-NN-result.json`. The
`phoenix/extract-tables.py` script converts a result JSON to CSV.

**Sections covered by the non-phonetic PDF** (pages confirmed by inspection):
- Pages 1–3: Mandatories — Textract quality good; reconciled against `phoenix/theory/mandatories.md`;
  one error corrected (`eye`: was `/Y-`, should be `/YI`). The pre-existing files used Tesseract
  + manual review and are mostly accurate.
- Pages 5–8: Briefs — not yet reconciled
- Pages 9–10: Phrases — not yet reconciled
- Page 4: Contractions — Textract returned 0 rows (layout issue); not yet reconciled
- Pages 11–17: Homonyms — Textract stroke notation is ambiguous (mixed phonetic/canonical,
  no leading `/`), book contains errors (e.g. `eight` written as `AIGT` in book but correct
  canonical stroke is `A*EUGT`). **Decision: hand-enter homonyms using the exercise tool**
  rather than relying on Textract. Page 12 (a–br) is done.
- Page 18: Months/days/states — not yet reconciled
- Pages 19–20: Punctuation — not yet reconciled

**Still not digitized** (from a separate physical book section):
- **Theory summary section**: explains the phonetic rules themselves — what makes an entry
  "regular." Useful for validating the phonetic/exception classification. Scan and OCR.
- **37-page word list**: complete words with canonical strokes; cleaner training signal than
  the RTF dictionary. Assess OCR feasibility on a few pages first.
- **Number systems**: number-bar and rule-based. Assess whether model can learn the
  rule-based system directly vs. encoding as explicit rules.

### 1f: Corpus statistics
- Distribution of stroke sequence lengths (strokes per entry)
- Distribution of English output lengths (words/characters per entry)
- Vocabulary of steno strokes: how many unique strokes appear? How many appear rarely?
- Identify the most common suffixes (TPHAESZ, -Z, -G, -D, etc.) and prefixes
- Identify single-stroke phrases (briefs) vs. compositional entries

### Decision point
Complete mandatory audit and correction (1b'), corpus cleanup (1c), classification (1d),
and statistics (1f) before proceeding. Additional theory scanning (1e) can overlap with
later phases. Revise tokenization strategy if statistics reveal unexpected structure.

---

## Phase 2: Tokenization — DECIDED AND IMPLEMENTED

### Token assignments (fixed)

The full token table as implemented in `steno-flow/src/main.rs`:

| Range      | Count | Meaning |
|------------|------:|---------|
| 0–31       |    32 | `bbq-steno` replacement codes (suppress-space, cap-next, etc.) |
| 32–255     |   224 | ASCII / UTF-8 text bytes — token value equals the byte value |
| 256–280    |    25 | Steno keys, one per key, high bit to low bit: `# ^ + S- T- K- P- W- H- R- A- O- * -E -U -F -R -P -B -L -G -T -S -D -Z` |
| 281        |     1 | **BOST** — beginning of stroke (also end-of-output signal during inference) |
| 282        |     1 | **EOST** — end of stroke (start-of-output signal during inference) |
| 283–292    |    10 | **DEL 0–9** — delete-count for this stroke (single digit; DEL 0 = no deletion) |
| 293–301    |     9 | **DEL 10, 20, … 90** — for deletes ≥ 10; large deletes are a sum of tokens |
| 302+       |     ∞ | BPE merge tokens, learned from the corpus |

A `StrokeTranslation` encodes as: `BOST key… EOST DEL_n text_bytes…`

Large delete counts are split into tokens that sum to the total (e.g., DEL 16 = DEL\_10 [293] + DEL\_6 [289]).  DEL 0 is always emitted when `strokes == 1` (no rollback needed).

Note: the plan originally described a different token layout (0–28 for steno keys); the implementation above is the authoritative one.

### BPE over steno keys — IMPLEMENTED (`steno-tok train`)
- Start from the 25 atomic key tokens; BPE merges start at token 29
- Pair counting skips across boundary tokens (SEP, BOS, EOS, FORCE) — no cross-entry merges
- Recalculate pair counts from scratch each iteration (fast enough: ~200k tokens, sub-second)
- First merges discovered are real steno structure: PH (token 29, freq 9974), -EU (30),
  -FP (31), AO (32), then PH-FP (33, the period brief) — the algorithm finds theory structure
- Training log shows recursive expansion: `Merge 4: ((P- H-) (-F -P)) -> 33 [freq=6031]`
- Corpus: 10,660 entries, 283,962 tokens; 64 merges reduces to 64.1% of original size

### Rationale for key-level BPE over stroke-level tokens
- Key-level generalizes to completely novel stroke combinations (proper nouns, novel words)
- Stroke-level tokenization would have poor or zero coverage of unseen strokes
- The 25-key atom set has no unknown tokens — every possible steno input is representable
- BPE discovers real phonetic clusters (PH, AO, -FP, TK, PW, etc.) as compound tokens

### English tokenization (to be built — Phase 3 prerequisite)
- Separate BPE vocabulary, independent of the steno vocabulary
- Built from the English text side of the aligned training corpus
- Common outputs (" the", " and", period brief text) become single tokens quickly
- Starting point: characters as atoms; build up from there

---

## Phase 3: Steno → English Model

Build the decoding model first — it has cleaner training signal and is the primary use case.

### Architecture decision: sequence labeling, not seq2seq

The standard encoder-decoder with cross-attention is **not** the right architecture here.
Key insight: the NFA already provides exact per-stroke alignment. Every stroke always produces
a concrete `(delete_count, text)` event — there is no "nothing" output and no alignment
ambiguity to solve. This makes the problem fundamentally different from speech recognition
or machine translation, where alignment must be learned.

**Why not RNN-Transducer**: RNN-T is designed for long audio input (~500–1000 frames per
sentence) mapped to short output (~20–30 subword tokens), ratio ~20:1. The blank token
handles the many input frames that produce no output. For steno, input and output lengths
are roughly 1:1; every stroke produces output; alignment is given. RNN-T solves a problem
we don't have.

**Target architecture: causal encoder + per-position output head**
- A causal (left-to-right attention only) transformer encoder over steno BPE tokens
- Causal attention ensures streaming: each stroke's output depends only on current and
  prior strokes, never future ones
- For each stroke position, a structured output head produces:
  - `delete_count`: classification over small integers (0–N)
  - `english_tokens`: a short autoregressive decoder generating English BPE tokens until
    a stop token; usually 1–3 tokens per stroke
- No cross-attention, no decoder attending to encoder — simpler than full seq2seq

**Speculative output**: the model always produces output immediately (no lookahead wait).
Waiting until disambiguation was tried with the NFA and was too slow in practice (often
2–5 strokes behind). The model emits its best guess and corrects via delete_count, matching
how the NFA works and what a keyboard user expects.

**Embedding dimensions**: start small — `d_model` of 64–128 is likely sufficient. Steno
has low entropy per token (highly structured, small alphabet). The embedding table at
200 tokens × 64 floats is negligible. Scale up only if quality demands it.

**ML framework**: PyTorch with CUDA. PyTorch is the dominant research framework and has
native CUDA support (`.to('cuda')` moves tensors/models transparently). On-device
deployment is a future concern; address if/when needed.

**Context window**: the practical steno context is short. The longest Phoenix dictionary
entries are 8 strokes, but multi-stroke entries that matter in practice are 2–4 strokes.
A window of 8–16 steno tokens (fewer after BPE merging) is almost certainly sufficient.
Use KV-cache with hard truncation for streaming: cache key/value pairs for in-window
tokens, discard on slide, only compute new tokens on each step.

### Training signal: NFA-aligned corpus

Run the NFA over the exercise corpus to produce a fully-aligned parallel dataset:
- For each stroke in sequence: `(stroke_token_sequence, delete_count, english_text)`
- This is ground-truth alignment with no ambiguity — the NFA solved alignment already
- English text → tokenize with English BPE to get `english_token_sequence`
- This is cleaner training signal than raw (steno, english) pairs without alignment

### 3a: Baseline: dictionary lookup only
- Establish baseline accuracy using the existing NFA on the held-out test set
- Measure untranslate rate, error rate on validation examples
- This is the floor the model must beat on known words and the ceiling to aspire to

### 3b: Build English tokenizer
- BPE over the English output side of the aligned corpus
- Inspect: do common steno outputs (" the", " and", punctuation text) become single tokens?
- Decide vocabulary size (likely 256–1024 for the exercise corpus scale)

### 3c: Initial model
- Implement causal encoder + structured output head as described above
- Start small: 2–4 layers, d_model=64 or 128
- Train on NFA-aligned (phonetically-regular) exercise corpus only — exception entries
  are handled by the dictionary and excluded from model training (see Phase 1d)
- Evaluate: exact match on held-out set, delete_count accuracy, English token accuracy

### 3d: Inference decoding and confidence visibility

**Token selection**: the current implementation uses greedy argmax (`logits.argmax()`).
This is appropriate for deterministic transduction — sampling from the distribution would
introduce random noise into what should be a deterministic mapping. Argmax is the right
default.

**The real concern — uncertainty visibility**: argmax always acts confident, even when
two tokens have nearly equal logit values. To make failures easier to diagnose:
- After softmax, report the top-token probability for each generated token
- Flag any generation step where `max(softmax(logits))` falls below a threshold
  (e.g. 0.8) as a *low-confidence* prediction
- Optionally show the top-k (e.g. k=3) candidates and their probabilities for flagged
  steps, so you can see what the model was "choosing between"
- Sequence-level confidence: the product (or min) of per-token probabilities; sequences
  below a threshold are candidates for dictionary fallback in the hybrid system (3f)

This is distinct from *sampling* — we still take the argmax, but we surface the score
so that failures can be categorized as confident-wrong vs. uncertain.

### 3e: Probe generalization
- Test on proper nouns not in training set (construct test cases from novel strokes)
- Test on novel stroke combinations: does the model produce phonetically plausible output?
- Measure whether BPE merge structure helps generalize (compound tokens like PH, AO)

### 3f: Hybrid: model + dictionary
- When the stroke sequence is known to the dictionary, use the dictionary (exact, reliable)
- When unknown, fall back to the model
- Measure what fraction of real-world novel input falls to the model

### Decision point
Evaluate whether the model meaningfully improves on novel/failure cases before investing
in English→Steno.

### Side application: dictionary cleanup
A trained model assigns a perplexity to every dictionary entry — how surprising is this
mapping given everything else the model learned? High-perplexity entries are candidates
for review:
- Theory inconsistencies (e.g., "penny-wise" entry built on an older theory)
- Number-bar entries irrelevant to this user's writing style
- Roman numeral entries using an archaic stroke pattern (e.g., ROEPL/ROEPL/1#/0#/0#/0#)
- Entries unreachable under the NFA's greedy match (dominated by shorter prefixes)
Pruning the Phoenix dictionary benefits RP2040 flash usage and training data quality.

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

1. **Tokenization**: SETTLED — key-level BPE, tokens 0–28 fixed, merges from 29
2. **One model or two**: start with two separate models; revisit shared encoder if useful
3. **Punctuation/symbol strokes**: keep out of model (handled by explicit code) for now
4. **Training data augmentation**: can the full 160k-entry dictionary augment the 10k
   exercises without introducing too much noise from ambiguous entries?
5. **Output token space for English**: SETTLED — BPE on English side, built from the
   output text of the NFA-aligned corpus; vocabulary size TBD (likely 256–1024)
6. **How many steno BPE tokens**: unclear; run training to natural stopping point (no pair
   frequency > 1) and inspect — the right number is wherever the merges stop finding
   meaningful steno structure and start merging noise
7. **Context window size**: likely 8–16 steno tokens sufficient; verify empirically during
   Phase 3 by measuring whether accuracy improves with longer windows
8. **Delete count range**: what is the maximum delete_count seen in NFA-aligned corpus?
   Determines the classification head size; likely small (< 20 characters)
