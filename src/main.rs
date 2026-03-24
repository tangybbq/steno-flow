//! steno-tok: tokenize steno exercise files for ML training.
//!
//! ## Token assignments
//!
//! Tokens 0–31    : Replacement codes from bbq-steno/replacements.rs
//!                  (suppress-space, cap-next, etc.)
//! Tokens 32–255  : ASCII / UTF-8 text bytes
//! Tokens 256–280 : Steno key tokens, one per key in bit order high→low (25 keys):
//!   256=#  257=^  258=+  259=S-  260=T-  261=K-  262=P-  263=W-  264=H-  265=R-
//!   266=A- 267=O- 268=*  269=-E  270=-U  271=-F  272=-R  273=-P  274=-B  275=-L
//!   276=-G 277=-T 278=-S 279=-D  280=-Z
//! Token 281      : BOST — beginning of stroke
//! Token 282      : EOST — end of stroke
//! Tokens 283–292 : DEL 0–9  (single-token delete counts)
//! Tokens 293–301 : DEL 10, 20, … 90  (multi-of-10 delete counts)
//! Tokens 302+    : BPE merges (assigned during training)
//!
//! Note: the plan document says 256–279 for steno keys, but there are 25 keys
//! (bits 24..=0), so the range is 256–280 and subsequent tokens shift by one.
//!
//! Large deletes are a sequence of DEL tokens summing to the total
//! (e.g., DEL 16 = DEL 10 [293] + DEL 6 [289]).  DEL 0 means no deletion.

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use bbq_steno::dict::{Action, Dict, Lookup};
use bbq_steno::memdict::MemDict;
use bbq_steno::{Replacement, Stroke};
use clap::{Parser, Subcommand};

mod exercises;
use exercises::ExerciseReader;

pub const TOK_STENO_BASE: u16 = 256; // first steno key token; key i → 256+i (25 keys: 256–280)
pub const TOK_BOST: u16 = 281;       // beginning of stroke
pub const TOK_EOST: u16 = 282;       // end of stroke
pub const TOK_DEL_0: u16 = 283;      // DEL 0 (no deletion); DEL n → 283+n for n=0..=9
pub const TOK_DEL_10: u16 = 293;     // DEL 10; DEL 10n → 293+(n-1) for n=1..=9
pub const TOK_BPE_BASE: u16 = 302;   // first BPE merge token

/// Key names for bits 24..=0, in order from high bit to low bit.
pub const KEY_NAMES: &[&str] = &[
    "#",   // 0  bit 24
    "^",   // 1  bit 23
    "+",   // 2  bit 22
    "S-",  // 3  bit 21
    "T-",  // 4  bit 20
    "K-",  // 5  bit 19
    "P-",  // 6  bit 18
    "W-",  // 7  bit 17
    "H-",  // 8  bit 16
    "R-",  // 9  bit 15
    "A-",  // 10 bit 14
    "O-",  // 11 bit 13
    "*",   // 12 bit 12
    "-E",  // 13 bit 11
    "-U",  // 14 bit 10
    "-F",  // 15 bit 9
    "-R",  // 16 bit 8
    "-P",  // 17 bit 7
    "-B",  // 18 bit 6
    "-L",  // 19 bit 5
    "-G",  // 20 bit 4
    "-T",  // 21 bit 3
    "-S",  // 22 bit 2
    "-D",  // 23 bit 1
    "-Z",  // 24 bit 0
];



#[derive(Parser)]
#[command(about = "Steno tokenization and BPE training tools")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Encode exercise files to a numeric token corpus (one entry per line)
    Encode {
        /// Directory containing exercise files
        dir: PathBuf,
    },
    /// Learn BPE merge rules from an encoded corpus
    Train {
        /// Encoded corpus file (output of `encode`)
        corpus: PathBuf,
        /// Maximum number of BPE merges to learn
        #[arg(short, long, default_value = "256")]
        max_merges: usize,
    },
    /// Decode exercises: look up strokes through the dictionary and print word groupings
    Decode {
        /// Directory containing exercise files
        dir: PathBuf,
        /// Path to the binary dictionary
        #[arg(long, default_value = "../bbq-tool/full.bin")]
        dict: String,
    },
}

fn cmd_encode(_dir: &PathBuf) -> Result<()> {
    eprintln!("encode: not yet implemented with the new token format");
    Ok(())
}

/// Returns true for tokens that must not participate in a BPE merge.
/// BOST and EOST are the stroke delimiters; merges must not cross them.
fn is_boundary(t: u16) -> bool {
    t == TOK_BOST || t == TOK_EOST
}

/// Read an encoded corpus into one Vec<u16> per line, parsing space-separated integers.
fn read_corpus(path: &PathBuf) -> Result<Vec<Vec<u16>>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("reading corpus {}", path.display()))?;
    let mut entries = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<u16> = line
            .split_ascii_whitespace()
            .map(|s| s.parse::<u16>().with_context(|| format!("bad token {:?}", s)))
            .collect::<Result<_>>()?;
        entries.push(tokens);
    }
    Ok(entries)
}

/// Count adjacent pairs in the corpus, skipping any pair where either token is a boundary.
fn count_pairs(corpus: &[Vec<u16>]) -> std::collections::HashMap<(u16, u16), usize> {
    let mut counts = std::collections::HashMap::new();
    for entry in corpus {
        for pair in entry.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if !is_boundary(a) && !is_boundary(b) {
                *counts.entry((a, b)).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// Replace all non-overlapping occurrences of (a, b) in the corpus with `new_tok`.
fn apply_merge(corpus: &mut Vec<Vec<u16>>, a: u16, b: u16, new_tok: u16) {
    for entry in corpus.iter_mut() {
        let mut out = Vec::with_capacity(entry.len());
        let mut i = 0;
        while i < entry.len() {
            if i + 1 < entry.len() && entry[i] == a && entry[i + 1] == b {
                out.push(new_tok);
                i += 2;
            } else {
                out.push(entry[i]);
                i += 1;
            }
        }
        *entry = out;
    }
}

/// Recursively expand a token to a human-readable string.
///
/// Steno key tokens (256–280) expand to their key name ("S-", "-T", etc.).
/// Structural tokens expand to a short label ("BOST", "EOST", "DEL_n").
/// Merged tokens expand recursively as "(left right)".
fn expand_token(tok: u16, merges: &[(u16, u16)]) -> String {
    if tok >= TOK_STENO_BASE && (tok as usize) < (TOK_STENO_BASE as usize + KEY_NAMES.len()) {
        return KEY_NAMES[(tok - TOK_STENO_BASE) as usize].to_string();
    }
    match tok {
        TOK_BOST => "BOST".to_string(),
        TOK_EOST => "EOST".to_string(),
        t if t >= TOK_DEL_0 && t < TOK_DEL_10 => format!("DEL_{}", t - TOK_DEL_0),
        t if t >= TOK_DEL_10 && t < TOK_BPE_BASE => {
            format!("DEL_{}", (t - TOK_DEL_10 + 1) * 10)
        }
        _ => {
            let idx = (tok - TOK_BPE_BASE) as usize;
            let (a, b) = merges[idx];
            format!("({} {})", expand_token(a, merges), expand_token(b, merges))
        }
    }
}

fn cmd_train(corpus_path: &PathBuf, max_merges: usize) -> Result<()> {
    let mut corpus = read_corpus(corpus_path)?;

    let total_tokens: usize = corpus.iter().map(|e| e.len()).sum();
    eprintln!(
        "Loaded {} entries, {} tokens",
        corpus.len(),
        total_tokens
    );

    // Print a header so the merge file is self-documenting.
    // Each line: `a b` — the pair merged to produce token (302 + line_index).
    println!("# BPE merge table: line N (0-indexed) defines token {}", TOK_BPE_BASE);
    println!("# Format: a b  ->  token (N + {})", TOK_BPE_BASE);

    let mut merges: Vec<(u16, u16)> = Vec::new();
    let mut next_tok = TOK_BPE_BASE;

    for merge_idx in 0..max_merges {
        let counts = count_pairs(&corpus);
        let Some((&(a, b), &freq)) = counts.iter().max_by_key(|(_, &v)| v) else {
            eprintln!("No more pairs — stopping after {} merges", merge_idx);
            break;
        };
        if freq < 2 {
            eprintln!("Best pair frequency is 1 — stopping after {} merges", merge_idx);
            break;
        }

        eprintln!(
            "Merge {}: ({} {}) -> {} [freq={}]",
            merge_idx,
            expand_token(a, &merges),
            expand_token(b, &merges),
            next_tok,
            freq
        );
        println!("{} {}", a, b);

        merges.push((a, b));
        apply_merge(&mut corpus, a, b, next_tok);
        next_tok += 1;
    }

    let final_tokens: usize = corpus.iter().map(|e| e.len()).sum();
    eprintln!(
        "Done. Corpus reduced from {} to {} tokens ({:.1}% of original)",
        total_tokens,
        final_tokens,
        100.0 * final_tokens as f64 / total_tokens as f64
    );

    Ok(())
}

/// Load a binary `.bin` dictionary, leaking its backing buffer so the returned
/// `Vec<Dict>` has a `'static` lifetime as required by `MemDict`.
fn load_dict(path: &str) -> Result<Vec<Dict>> {
    let data = fs::read(path)
        .with_context(|| format!("reading dictionary {path}"))?;
    let data: &'static [u8] = data.leak();
    let dicts = unsafe { MemDict::from_raw_ptr(data.as_ptr()) };
    Ok(dicts)
}

/// A single steno stroke paired with the raw dictionary replacement it produced.
///
/// The `text` is whatever `Lookup::add` returned for this stroke at the time
/// it was processed.  `strokes` is the count from `Action::Add`: a value
/// greater than 1 means this stroke completed a multi-stroke dictionary entry
/// that consumed that many strokes total, superseding the translations of the
/// preceding `strokes - 1` entries.  That interpretation is left to the caller.
pub struct StrokeTranslation {
    pub stroke: Stroke,
    pub text: Vec<Replacement>,
    pub strokes: usize,
}

impl StrokeTranslation {
    /// Encode this stroke as a token sequence:
    /// `BOST key... EOST DEL_n text_bytes...`
    ///
    /// The DEL count is `strokes - 1`, encoded as a sequence of DEL tokens
    /// summing to that value (DEL 10/20/.../90 for the tens, DEL 0-9 for the
    /// remainder).  DEL 0 is always emitted when the count is zero.
    ///
    /// The text bytes come from `Replacement::encode(&self.text).as_bytes()`:
    /// replacement codes are low bytes (0x01–0x1f) and ASCII text is 0x20–0x7f,
    /// both mapping directly to token values per the token assignment table.
    pub fn to_tokens(&self) -> Vec<u16> {
        let mut tokens = Vec::new();

        tokens.push(TOK_BOST);
        let raw = self.stroke.into_raw();
        for i in 0u32..25 {
            let bit = 24 - i;
            if raw & (1 << bit) != 0 {
                tokens.push(TOK_STENO_BASE + i as u16);
            }
        }
        tokens.push(TOK_EOST);

        let del = self.strokes - 1;
        let tens = del / 10;
        let ones = del % 10;
        if tens > 0 {
            tokens.push(TOK_DEL_10 + (tens as u16 - 1));
        }
        if ones > 0 || tens == 0 {
            tokens.push(TOK_DEL_0 + ones as u16);
        }

        for &byte in Replacement::encode(&self.text).as_bytes() {
            tokens.push(byte as u16);
        }

        tokens
    }
}

/// Feed `strokes` through a fresh `Lookup` and return the decoded words.
///
/// Each element of the returned vec is one word, represented as an ordered
/// list of `StrokeTranslation`s — one per stroke contributing to that word.
///
/// Word boundaries are determined by two rules:
///
/// 1. When `Action::Add` has `strokes > 1`, the action consumed that many
///    strokes total; the preceding `strokes - 1` groups are merged into the
///    current one.  Each stroke retains the translation it had at the time
///    it was processed.
/// 2. Any group whose final stroke has a `text` starting with
///    `Replacement::DeleteSpace` is attached to the preceding word rather
///    than starting a new one.
fn decode_entry(strokes: &[Stroke], dicts: &[Dict]) -> Vec<Vec<StrokeTranslation>> {
    let mut lookup = Lookup::new(dicts.to_vec());

    let mut groups: Vec<Vec<StrokeTranslation>> = Vec::new();
    for &stroke in strokes {
        match lookup.add(stroke) {
            Action::Undo => {
                groups.pop();
            }
            Action::Add { text, strokes: count } => {
                // Merge the last count-1 groups into this one, preserving
                // each stroke's translation as it was recorded.
                let merge_from = groups.len().saturating_sub(count - 1);
                let mut group: Vec<StrokeTranslation> =
                    groups.drain(merge_from..).flatten().collect();
                group.push(StrokeTranslation { stroke, text, strokes: count });
                groups.push(group);
            }
        }
    }

    // Attach any group starting with DeleteSpace to the preceding word.
    let mut words: Vec<Vec<StrokeTranslation>> = Vec::new();
    for group in groups {
        let attach = matches!(
            group.last().and_then(|st| st.text.first()),
            Some(Replacement::DeleteSpace)
        );
        if attach && !words.is_empty() {
            words.last_mut().unwrap().extend(group);
        } else {
            words.push(group);
        }
    }

    words
}

fn cmd_decode(dir: &PathBuf, dict_path: &str) -> Result<()> {
    let dicts = load_dict(dict_path)?;
    let reader = ExerciseReader::new(dir)?;

    for (strokes, _translation) in reader {
        let words = decode_entry(&strokes, &dicts);
        for word in words {
            let stroke_str = word
                .iter()
                .map(|st| st.stroke.to_string())
                .collect::<Vec<_>>()
                .join("/");
            let replacements: Vec<_> = word.iter().map(|st| &st.text).collect();
            println!("{}\t{:?}", stroke_str, replacements);

            let token_str = word
                .iter()
                .flat_map(|st| st.to_tokens())
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            println!("{}", token_str);
        }
    }

    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match &args.cmd {
        Cmd::Encode { dir } => cmd_encode(dir),
        Cmd::Train { corpus, max_merges } => cmd_train(corpus, *max_merges),
        Cmd::Decode { dir, dict } => cmd_decode(dir, dict),
    }
}
