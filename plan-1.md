# Plan for Steno Flow 1

This first plan will use a fairly traditional transformer model, but with a much smaller model size
than used for LLMs.

## Tokenization and corpus

- The input to the corpus starts as the steno strokes from the phoenix exercises.
- These are run through the phoenix dictionary for a stroke-by-stroke translation.
- Translations are raw dictionary output — the encoding used in `bbq-steno/replacements.rs`.
  No Plover format strings. No joined or capitalized output. Context management (space suppression,
  auto-cap, etc.) is handled entirely in the controlling software, not by the model.

- For each stroke, we interleave:
  - The stroke itself (BOST, steno keys, EOST)
  - A DEL token indicating how many characters to delete
  - The raw translation to insert (bytes + replacement codes)

- We want to separate this output into words to build a frequency-annotated word list. Word boundary
  detection requires lookahead — a stroke cannot be known to end a word until we confirm no
  subsequent stroke extends it into a longer match. The practical approach is to run the full
  translation over the corpus first, then scan the result in reverse:
  - A word boundary exists where there is a space in the final rendered output that was not
    subsequently deleted by a longer match (i.e., was not the site of a `Layout.add` extension).
  - A translate that begins with a suppress-space replacement code is explicitly *not* a word
    boundary — it attaches to the preceding word.
  - The first word is a special case, as the translator starts in "suppress space" and "caps next"
    mode; this is tracked in software, not in the token stream.
  - The word list will have an associated frequency.
  This word separation is not included in the stream, but used to generate an individual word list.

- Multi-stroke entries are included in the word list as complete entries. Intermediate strokes
  (any prefix of a multi-stroke entry) are also included, because any stroke is a valid standalone
  entry for a steno user. The model trains on both. (Specific steno examples are omitted here as
  the details depend on the actual dictionary and corpus.)

- At this point, our output consists of a list of individual words as the interleaved steno above,
  and the corpus list, which consists of full sentences or exercises from the corpus.

## Token space

The initial (pre-BPE) token space is:

| Range | Contents |
|-------|----------|
| 0–31 | Replacement codes from `bbq-steno/replacements.rs` (suppress-space, cap-next, etc.) |
| 32–255 | ASCII / UTF-8 text bytes |
| 256–280 | Steno key tokens (one per key, in order; 25 keys) |
| 281 | BOST — beginning of stroke |
| 282 | EOST — end of stroke |
| 283–292 | DEL 0–9 (single-token delete counts) |
| 293–301 | DEL 10, 20, … 90 (multi-of-10 delete counts) |
| 302+ | BPE merges over the full token stream |

Large deletes are encoded as a sequence of DEL tokens summing to the total
(e.g., DEL 16 = DEL 10 + DEL 6). DEL 0 is valid and means no deletion.

Notably there is a single token space for input and output. The model works like a traditional
transformer where each generated output token becomes part of the next context.

## Stream format

The stream is assembled as:

    BOST key key ... key EOST DEL_n raw_translation BOST key key ... key EOST ...

- The context starts with a BOST and the first stroke's keys followed by EOST.
- The model is trained to predict all tokens after EOST up to and including the next BOST.
- Back-propagation only occurs in the spans between EOST and the next BOST. The model is never
  expected to generate steno keys.

## Undo

The undo stroke is handled entirely in the controlling software. It rewinds both the rendered output
and the model context. If the user undoes many strokes, the context can be re-synthesized by
replaying the retained stroke history. The model has no undo token and no awareness of undo.

## Inference

- A user-input stroke appends its key tokens and EOST to the context, then inference runs until
  the next BOST is generated.
- The model output (raw replacement codes + bytes) is fed through the context-management logic
  extracted from `Lookup`, which applies space joining, capitalization, etc. to produce rendered
  text.
- Context can be reset when the context window fills. On reset, retain enough recent strokes to
  cover the longest dictionary entry and re-synthesize those into a fresh context. There will be a
  brief pause, but this is acceptable.

## Changes needed in bbq-steno

- `Lookup` needs an option to return the raw translation (pre-context-application) rather than
  the rendered string.
- The context state machine within `Lookup` needs to be extractable so the inference layer can
  drive it independently of the model.

## Training

- Training is driven by the word list, not directly by the corpus:
  - Build training sequences by choosing words at random (weighted by frequency) until the context
    window is full.
  - This trains on the full context with words appearing in all positions.
  - Back-propagation only in the EOST→BOST spans; the model never predicts steno.

- The original corpus (full sentences/exercises) is used to:
  1. Build the BPE vocabulary (run BPE over the full token stream to learn merge rules).
  2. Validate that training on synthetic sentences generalizes to real exercise sequences.
