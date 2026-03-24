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

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use bbq_steno::dict::{Action, Dict, Lookup};
use bbq_steno::memdict::MemDict;
use bbq_steno::{Replacement, Stroke};
use clap::{Parser, Subcommand};

mod bpe;
mod exercises;
use bpe::BPE;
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
    /// Build a BPE merge table from an exercise corpus directory
    BuildBpe {
        /// Directory containing exercise files
        dir: PathBuf,
        /// Output file for the BPE merge table
        output: PathBuf,
        /// Path to the binary dictionary
        #[arg(long, default_value = "../bbq-tool/full.bin")]
        dict: String,
        /// Maximum number of BPE merges to learn
        #[arg(short, long, default_value = "256")]
        max_merges: u16,
    },
    /// Generate BPE-encoded training sequences from an exercise corpus
    Train {
        /// Directory containing exercise files
        exercises: PathBuf,
        /// BPE merge table (output of `build-bpe`)
        bpe: PathBuf,
        /// Path to the binary dictionary
        #[arg(long, default_value = "../bbq-tool/full.bin")]
        dict: String,
        /// Number of tokens per training sequence
        #[arg(long, default_value = "256")]
        context: usize,
        /// Number of training sequences to generate
        #[arg(long, default_value = "1000")]
        count: usize,
    },
    /// Decode exercises: look up strokes through the dictionary and print word groupings
    Decode {
        /// Directory containing exercise files
        dir: PathBuf,
        /// Path to the binary dictionary
        #[arg(long, default_value = "../bbq-tool/full.bin")]
        dict: String,
    },
    /// Decode a space-separated token stream from stdin to human-readable text
    ///
    /// BOST prints "/" (with a newline before each except the first), EOST prints "/: ",
    /// DEL tokens print <DEL5> etc. (DEL 0 is suppressed), text bytes are decoded as
    /// UTF-8 (control chars and invalid bytes shown as \u{XXXX}).
    DecodeTokens {
        /// BPE merge table (output of `build-bpe`)
        bpe: PathBuf,
    },
}

/// A word from the exercise corpus: its packed BPE token sequence and occurrence count.
struct WordEntry {
    tokens: Vec<u16>,
    count: usize,
}

/// Build a frequency table of words from the exercise corpus.
///
/// Each key is the sequence of strokes that produces the word.  Words that
/// appear in multiple exercises are merged by incrementing the count; the
/// token sequence is computed once on the first encounter.
fn build_word_map(
    dir: &PathBuf,
    dicts: &[Dict],
    bpe: &BPE,
) -> Result<HashMap<Vec<u32>, WordEntry>> {
    let reader = ExerciseReader::new(dir)?;
    let mut map: HashMap<Vec<u32>, WordEntry> = HashMap::new();

    for (strokes, _translation) in reader {
        let words = decode_entry(&strokes, dicts);
        for word in words {
            let key: Vec<u32> = word.iter().map(|st| st.stroke.into_raw()).collect();
            let entry = map.entry(key).or_insert_with(|| {
                let raw: Vec<u16> = word.iter().flat_map(|st| st.to_tokens()).collect();
                WordEntry { tokens: bpe.pack(&raw), count: 0 }
            });
            entry.count += 1;
        }
    }

    Ok(map)
}

/// Pick a random word from the frequency table, weighted by occurrence count.
fn pick_word<'a>(
    map: &'a HashMap<Vec<u32>, WordEntry>,
    total: usize,
    rng: &mut impl rand::Rng,
) -> &'a WordEntry {
    let mut r = rng.gen_range(0..total);
    for entry in map.values() {
        if r < entry.count {
            return entry;
        }
        r -= entry.count;
    }
    map.values().next().expect("word map is non-empty")
}

fn cmd_build_bpe(
    dir: &PathBuf,
    dict_path: &str,
    output: &PathBuf,
    max_merges: u16,
) -> Result<()> {
    let dicts = load_dict(dict_path)?;
    let reader = ExerciseReader::new(dir)?;

    let mut corpus: Vec<u16> = Vec::new();
    let mut num_entries = 0usize;

    for (strokes, _translation) in reader {
        let words = decode_entry(&strokes, &dicts);
        for word in &words {
            for st in word {
                corpus.extend(st.to_tokens());
            }
        }
        num_entries += 1;
    }

    eprintln!(
        "Loaded {} exercise entries, {} tokens total",
        num_entries,
        corpus.len()
    );

    let bpe = BPE::build(&corpus, max_merges);
    bpe.save(output)?;
    eprintln!(
        "Saved {} merges to {}",
        bpe.num_merges(),
        output.display()
    );

    Ok(())
}

fn cmd_train(
    exercises: &PathBuf,
    dict_path: &str,
    bpe_path: &PathBuf,
    context: usize,
    count: usize,
) -> Result<()> {
    let bpe = BPE::load(bpe_path)?;
    let dicts = load_dict(dict_path)?;

    let map = build_word_map(exercises, &dicts, &bpe)?;
    let total_weight: usize = map.values().map(|e| e.count).sum();
    eprintln!(
        "Loaded {} unique words, {} total occurrences",
        map.len(),
        total_weight
    );

    let mut rng = rand::thread_rng();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for _ in 0..count {
        let mut buffer: Vec<u16> = Vec::with_capacity(context);
        while buffer.len() < context {
            let entry = pick_word(&map, total_weight, &mut rng);
            buffer.extend_from_slice(&entry.tokens);
        }
        buffer.truncate(context);

        let mut first = true;
        for tok in &buffer {
            if !first {
                write!(out, " ")?;
            }
            write!(out, "{}", tok)?;
            first = false;
        }
        writeln!(out)?;
    }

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

/// Flush a byte buffer to stdout, decoding as UTF-8.
///
/// Printable characters are emitted directly.  Control characters and invalid
/// UTF-8 byte sequences are shown as `\u{XXXX}`.
fn flush_bytes(buf: &mut Vec<u8>) {
    let mut i = 0;
    while i < buf.len() {
        match std::str::from_utf8(&buf[i..]) {
            Ok(s) => {
                for ch in s.chars() {
                    if ch.is_control() {
                        print!("\\u{{{:04X}}}", ch as u32);
                    } else {
                        print!("{}", ch);
                    }
                }
                i = buf.len();
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    let valid = std::str::from_utf8(&buf[i..i + valid_len]).unwrap();
                    for ch in valid.chars() {
                        if ch.is_control() {
                            print!("\\u{{{:04X}}}", ch as u32);
                        } else {
                            print!("{}", ch);
                        }
                    }
                    i += valid_len;
                }
                // Invalid byte — show as \u{XX}
                print!("\\u{{{:02X}}}", buf[i]);
                i += 1;
            }
        }
    }
    buf.clear();
}

fn cmd_decode_tokens(bpe_path: &PathBuf) -> Result<()> {
    use std::io::{BufRead, Write};

    let bpe = BPE::load(bpe_path)?;

    // Read all whitespace-separated token numbers from stdin.
    let stdin = std::io::stdin();
    let mut raw_tokens: Vec<u16> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line?;
        for word in line.split_whitespace() {
            if let Ok(n) = word.parse::<u16>() {
                raw_tokens.push(n);
            }
        }
    }

    // Expand all BPE merge tokens to base tokens.
    let tokens = bpe.unpack(&raw_tokens);

    let mut first_bost = true;
    let mut byte_buf: Vec<u8> = Vec::new();

    for tok in tokens {
        if tok == TOK_BOST {
            flush_bytes(&mut byte_buf);
            if first_bost {
                print!("/");
                first_bost = false;
            } else {
                println!();
                print!("/");
            }
        } else if tok == TOK_EOST {
            flush_bytes(&mut byte_buf);
            print!("/: ");
        } else if tok >= TOK_DEL_0 && tok < TOK_DEL_10 {
            flush_bytes(&mut byte_buf);
            let n = tok - TOK_DEL_0;
            if n > 0 {
                print!("<DEL{}>", n);
            }
            // DEL 0 is a no-op — suppress it
        } else if tok >= TOK_DEL_10 && tok < TOK_BPE_BASE {
            flush_bytes(&mut byte_buf);
            let n = (tok - TOK_DEL_10 + 1) * 10;
            print!("<DEL{}>", n);
        } else if tok < TOK_STENO_BASE {
            // Text byte (0–255); accumulate for UTF-8 decoding.
            byte_buf.push(tok as u8);
        } else if tok >= TOK_STENO_BASE && tok < TOK_BOST {
            // Steno key (256–280) — unexpected in output region but handle gracefully.
            flush_bytes(&mut byte_buf);
            let key_idx = (tok - TOK_STENO_BASE) as usize;
            if key_idx < KEY_NAMES.len() {
                print!("[{}]", KEY_NAMES[key_idx]);
            }
        } else {
            // Unexpanded BPE token (shouldn't occur after unpack).
            flush_bytes(&mut byte_buf);
            print!("<TOK{}>", tok);
        }
    }

    flush_bytes(&mut byte_buf);
    println!();
    std::io::stdout().flush()?;

    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match &args.cmd {
        Cmd::BuildBpe { dir, output, dict, max_merges } => {
            cmd_build_bpe(dir, dict, output, *max_merges)
        }
        Cmd::Train { exercises, bpe, dict, context, count } => {
            cmd_train(exercises, dict, bpe, *context, *count)
        }
        Cmd::Decode { dir, dict } => cmd_decode(dir, dict),
        Cmd::DecodeTokens { bpe } => cmd_decode_tokens(bpe),
    }
}
