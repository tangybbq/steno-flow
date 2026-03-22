This project explores using machine learning to build a steno transduction tool — translating
between steno strokes and English text, and vice versa. The goal is to capture both the Phoenix
theory and the user's personal writing style, and to generalize gracefully to novel input that
the dictionary cannot handle.

See PLAN.md for the detailed exploration plan.

# Assets

## Steno dictionary
- `~/plover/phoenix.rtf` — the canonical Phoenix theory dictionary (~160k entries). This encodes
  the *results* of the theory, not the theory rules themselves. Encoded via greedy longest-match
  NFA lookup.
- `~/plover/user.json` — personal overrides
- `~/plover/phoenix_fix.json` — Plover fixup (may or may not be active)
- `~/plover/rust.yaml` — small Rust-specific overrides
- `../bbq-steno` — Rust crate implementing the Stroke type and NFA-based dictionary lookup
- `../bbq-tool` — tool that encodes dictionaries into the binary format used by bbq-steno

## Exercise corpus
- `~/steno/steno-drill/phoenix/` — 183 exercise files, ~10,660 entries total
- Format: title line, blank line, then entries of the form `'translation': STOKE/STROKE/...`
- Multi-stroke words are separated by `/`; the entries represent how the user actually writes
  (not just one valid dictionary interpretation)
- Non-breaking space (`␣`) in translations is a drill artifact indicating a phrase; it does
  not appear in model input/output
- Some entries are single-stroke phrases ("matter of principle"), reflecting court-reporter briefs

# Problem framing

This is a **transduction** problem, not language understanding. The model needs to learn a
phonetic mapping with personal style — closer to grapheme-to-phoneme (G2P) models or translation
between closely related languages than to an LLM. This means compact architectures (millions of
parameters, not billions) are viable and real-time laptop inference is a realistic target.

## Steno → English (decoding)
- The dictionary handles this well for known words and phrases
- The model's role is to generalize to novel input: proper nouns, novel words, edge cases
- This is the direction needed for keyboard use (as fallback or augmentation)
- Deployment target is TBD: could be host-side (laptop) with dictionary as offline fallback,
  or eventually on a more capable keyboard CPU/NPU

## English → Steno (encoding)
- Harder: the mapping is ambiguous (many valid stroke sequences per word)
- Training signal comes from the exercise corpus (how the user actually writes)
- Useful for: practice tool generation, brief analysis, and as a feedback loop for improving
  the decoding model
- A working encoder also enables brief discovery: where the model produces shorter sequences
  than the dictionary, those are candidate briefs

## Hybrid architecture
Both directions are likely to work best as: *neural model for the general case* +
*NFA dictionary for high-frequency words and explicit exceptions*. The balance between these
two components is something to learn through experimentation.

# Compute infrastructure

## Development
- **Primary development machine**: MacBook M3 Pro (this machine) — used for all code
  development, exploration, and iteration
- **Training machine**: Ryzen 5950X (16-core/32-thread), 64GB RAM, RTX 3090 (24GB VRAM)
  — powered on only when needed due to power/heat; accessed via SSH
- **Sync strategy**: unison between the two machines

## Language choices
- **Data processing / corpus tooling**: Rust, consistent with the existing `bbq-steno`
  and `bbq-tool` infrastructure
- **ML framework**: TBD (TensorFlow and PyTorch are candidates); ML development and
  training runs will happen on the GPU machine via SSH

# Key open questions

- Steno tokenization: whole strokes as tokens (with BPE discovering subword structure like
  TPHAESZ for "-ness"), or decompose strokes into individual keys?
- One shared model or two separate models? A shared steno encoder could serve both directions,
  but two separate models may be simpler to iterate on initially.
- How to handle punctuation and symbol strokes, which are currently handled by explicit code
  in the firmware — likely keep them out of the model.
- How to structure the English→Steno feedback loop: what text to present, how to capture
  the user's responses to disagreements between model and user output.
