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
- `phoenix/exercises/` — 183 exercise files, ~10,660 entries total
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

# Theory reference materials

The `phoenix/theory/` directory contains transcriptions of the Phoenix Theory non-phonetic
reference guide (scanned PDF → OCR → cleaned up). These files are **proprietary and not
checked in to this repo** (copyright © 2014 Chicory Meadow, LLC); they live in the separate
`phoenix` git repository. Useful local references:
- `phoenix/theory/mandatories.md` — ~95 mandatory strokes with lesson numbers
- `phoenix/theory/contractions.md` — ~85 contraction strokes
- `phoenix/theory/briefs.md` — ~250 brief strokes with lesson numbers
- `phoenix/theory/phrases.md` — ~150 multi-word phrase strokes
- `phoenix/theory/homonyms.md` — ~400 homonym pairs with conflict distinction stroke rules
- `phoenix/theory/months-days-states.md` — months, days, all 50 states
- `phoenix/theory/punctuation.md` — punctuation symbols and function commands

## Phoenix theory book notation (phonetic shorthand)

The theory book uses phonetic single-letter abbreviations for left-hand consonant clusters.
Before comparing book strokes to canonical steno keys (as used in the corpus and dictionary),
these must be expanded:

| Book letter | Canonical keys | Sound |
|-------------|----------------|-------|
| B (initial) | PW | b |
| D (initial) | TK | d |
| F (initial) | TP | f |
| G (initial) | TKPW | g |
| J (initial) | SKWR | j |
| L (initial) | HR | l |
| M (initial) | PH | m |
| N (initial) | TPH | n |
| V (initial) | SR | v |
| N (final)   | -PB | n |
| M (final)   | -PL | m |

Examples: `MAEND` (Monday) → `PHAEPBD`; `GOEG` (going) → `TKPWOEG`;
`TAERN` (attorney) → `TAERPB`; `GUFMT` (government) → `TKPWUFPLT`.

## OCR workflow for scanned PDFs

### Local: Tesseract

Tools available (both installed via Homebrew):
- `pdftoppm` (from `poppler`) — renders PDF pages to images
- `tesseract` — OCR; must be run **from the same directory as the image file**

Workflow for a scanned PDF:
```sh
# Render at 300 DPI to TIFF (best quality for tesseract)
pdftoppm -r 300 -tiff input.pdf /tmp/prefix

# OCR each page (run from /tmp — tesseract requires local path)
cd /tmp
tesseract prefix-01.tif output-01 --psm 6

# For two-column pages, psm 4 may work better; psm 6 = uniform block
```

The spiral binding on Phoenix theory books causes left-margin noise in OCR output but
does not affect the content columns. Filter lines that are purely decorative characters.

### Cloud: AWS Textract (preferred for table pages)

AWS Textract dramatically outperforms Tesseract on the Phoenix theory book pages.
Tested on the briefs page (two dense columns, word/stroke/lesson): Textract correctly
split both columns into separate structured tables with 88–95% per-cell confidence,
got every stroke correct, and handled multi-stroke entries (e.g. `encourage → /N-/KURJ`).
Tesseract on the same page produced ~95% raw text accuracy but with significant layout
noise from the spiral binding.

The AWS CLI (`aws textract`) supports this natively — no extra tooling needed beyond
having credentials configured and `textract:AnalyzeDocument` permission.

**Single page (synchronous, local file, <5MB):**

Use the `phoenix/textract-page.py` script — it handles rendering and the API call:
```sh
phoenix/textract-page.py Phoenix-non-phonetic.pdf 5 > tmp/page-5-result.json
```

All 20 pages of `Phoenix-non-phonetic.pdf` have already been extracted and the results
are in `phoenix/tmp/page-NN-result.json`. Use `phoenix/extract-tables.py` to convert to CSV.

The script uses `fileb://` to pass the image to the AWS CLI. Do **not** use inline
base64 (`$(base64 < image.png)`) — at 200 DPI a page is ~2MB and base64-encoded ~2.7MB,
which exceeds macOS's 1MB `ARG_MAX` limit. The shell silently reports exit code 127
(indistinguishable from "command not found") when `execve` is rejected for E2BIG.

**All pages (async via S3, handles full multi-page PDF):**
```sh
# Upload PDF to S3, then:
aws textract start-document-analysis \
    --document-location '{"S3Object":{"Bucket":"...","Name":"...pdf"}}' \
    --feature-types '["TABLES"]' \
    --output json   # returns JobId

aws textract get-document-analysis --job-id <JobId>
```

**Required IAM permissions:** `textract:AnalyzeDocument` (sync) or
`textract:StartDocumentAnalysis` + `textract:GetDocumentAnalysis` (async).

**Post-processing notes:**
- Table cells have a leading `'` artifact from CSV quoting — strip it
- Multi-option stroke entries (e.g. `KO*N or C*T`) get merged into one cell — split on ` or `
- `California → /CA*`, `Colorado → /CO*` etc. preserve book phonetic shorthand (C=K) —
  apply the notation expander (see above) before comparing to canonical strokes

**Worth running on the existing `Phoenix-non-phonetic.pdf`** to check the `phoenix/theory/` files
already transcribed for corrections. The existing files were transcribed from Tesseract +
visual review; Textract may catch errors (e.g. `above → /B-V` not `/BV` as transcribed).

# Key open questions

- Steno tokenization: whole strokes as tokens (with BPE discovering subword structure like
  TPHAESZ for "-ness"), or decompose strokes into individual keys?
- One shared model or two separate models? A shared steno encoder could serve both directions,
  but two separate models may be simpler to iterate on initially.
- How to handle punctuation and symbol strokes, which are currently handled by explicit code
  in the firmware — likely keep them out of the model.
- How to structure the English→Steno feedback loop: what text to present, how to capture
  the user's responses to disagreements between model and user output.
