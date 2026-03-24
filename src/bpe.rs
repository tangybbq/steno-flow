//! BPE (Byte Pair Encoding) for steno token streams.
//!
//! BPE learns merge rules from a token corpus, compressing frequent adjacent
//! token pairs into new tokens.  The learned table can be saved and loaded for
//! later use, and applied to pack/unpack token streams.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result};

use crate::{KEY_NAMES, TOK_BPE_BASE, TOK_BOST, TOK_DEL_0, TOK_DEL_10, TOK_EOST, TOK_STENO_BASE};

/// Returns true for tokens that must not participate in a BPE merge.
fn is_boundary(t: u16) -> bool {
    t == TOK_BOST || t == TOK_EOST
}

/// Count adjacent pairs in the corpus, skipping pairs where either token is a boundary.
fn count_pairs(corpus: &[u16]) -> HashMap<(u16, u16), usize> {
    let mut counts = HashMap::new();
    for pair in corpus.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if !is_boundary(a) && !is_boundary(b) {
            *counts.entry((a, b)).or_insert(0) += 1;
        }
    }
    counts
}

/// Replace all non-overlapping occurrences of (a, b) in the corpus with `new_tok`.
fn apply_merge(corpus: &mut Vec<u16>, a: u16, b: u16, new_tok: u16) {
    let mut out = Vec::with_capacity(corpus.len());
    let mut i = 0;
    while i < corpus.len() {
        if i + 1 < corpus.len() && corpus[i] == a && corpus[i + 1] == b {
            out.push(new_tok);
            i += 2;
        } else {
            out.push(corpus[i]);
            i += 1;
        }
    }
    *corpus = out;
}

/// Expand a token to a human-readable string, using a partial or complete merges list.
///
/// Used during `build` (where merges is still growing) and in `BPE::expand_token`.
fn expand_token_with(tok: u16, merges: &[(u16, u16)]) -> String {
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
        t if t < TOK_STENO_BASE => format!("0x{:02x}", t),
        _ => {
            let idx = (tok - TOK_BPE_BASE) as usize;
            if idx < merges.len() {
                let (a, b) = merges[idx];
                format!("({} {})", expand_token_with(a, merges), expand_token_with(b, merges))
            } else {
                format!("TOK_{}", tok)
            }
        }
    }
}

/// A learned BPE merge table for steno token streams.
///
/// Each merge at index `i` defines token `TOK_BPE_BASE + i` as the result of
/// merging the adjacent pair `(a, b)`.
pub struct BPE {
    merges: Vec<(u16, u16)>,
}

impl BPE {
    /// Build a BPE table from a flat token corpus.
    ///
    /// The corpus is a concatenation of all training entries.  BOST and EOST
    /// tokens act as natural merge boundaries — pairs that include either are
    /// never merged.
    ///
    /// `limit` is the maximum number of merge rules to learn.  Building stops
    /// early if no pair appears more than once.
    ///
    /// Progress is logged to stderr.
    pub fn build(corpus: &[u16], limit: u16) -> BPE {
        let mut working = corpus.to_vec();
        let mut merges: Vec<(u16, u16)> = Vec::new();
        let mut next_tok = TOK_BPE_BASE;

        for merge_idx in 0..limit {
            let counts = count_pairs(&working);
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
                expand_token_with(a, &merges),
                expand_token_with(b, &merges),
                next_tok,
                freq,
            );

            merges.push((a, b));
            apply_merge(&mut working, a, b, next_tok);
            next_tok += 1;
        }

        let final_tokens = working.len();
        eprintln!(
            "Done. Corpus reduced from {} to {} tokens ({:.1}% of original)",
            corpus.len(),
            final_tokens,
            100.0 * final_tokens as f64 / corpus.len() as f64,
        );

        BPE { merges }
    }

    /// Save the BPE merge table to a file.
    ///
    /// The format is plain text: comment lines starting with `#`, then one
    /// `a b` pair per line.  Line N (0-indexed, ignoring comments) defines
    /// the merge token `TOK_BPE_BASE + N`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut f = fs::File::create(path)
            .with_context(|| format!("creating {}", path.display()))?;
        writeln!(
            f,
            "# BPE merge table: line N (0-indexed) defines token {}+N",
            TOK_BPE_BASE
        )?;
        writeln!(
            f,
            "# Format: a b  (pair merged into token N + {})",
            TOK_BPE_BASE
        )?;
        for &(a, b) in &self.merges {
            writeln!(f, "{} {}", a, b)?;
        }
        Ok(())
    }

    /// Load a BPE merge table from a file previously saved with [`BPE::save`].
    #[allow(dead_code)]
    pub fn load(path: impl AsRef<Path>) -> Result<BPE> {
        let path = path.as_ref();
        let f = fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let reader = std::io::BufReader::new(f);
        let mut merges = Vec::new();
        for (lineno, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("reading {}", path.display()))?;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_ascii_whitespace().collect();
            if parts.len() != 2 {
                anyhow::bail!(
                    "{}:{}: expected 'a b', got {:?}",
                    path.display(),
                    lineno + 1,
                    line
                );
            }
            let a = parts[0].parse::<u16>().with_context(|| {
                format!("{}:{}: bad token {:?}", path.display(), lineno + 1, parts[0])
            })?;
            let b = parts[1].parse::<u16>().with_context(|| {
                format!("{}:{}: bad token {:?}", path.display(), lineno + 1, parts[1])
            })?;
            merges.push((a, b));
        }
        Ok(BPE { merges })
    }

    /// Pack a token stream by applying BPE merges.
    ///
    /// All learned merge rules are applied in order; frequent pairs are replaced
    /// with their assigned merge token.  The output is compressed relative to
    /// the input.
    #[allow(dead_code)]
    pub fn pack(&self, tokens: &[u16]) -> Vec<u16> {
        let mut result = tokens.to_vec();
        for (idx, &(a, b)) in self.merges.iter().enumerate() {
            let new_tok = TOK_BPE_BASE + idx as u16;
            apply_merge(&mut result, a, b, new_tok);
        }
        result
    }

    /// Unpack a token stream by expanding BPE merge tokens back to base tokens.
    ///
    /// Base tokens (below `TOK_BPE_BASE`) pass through unchanged.
    #[allow(dead_code)]
    pub fn unpack(&self, tokens: &[u16]) -> Vec<u16> {
        let mut result = Vec::new();
        for &tok in tokens {
            self.expand_into(tok, &mut result);
        }
        result
    }

    #[allow(dead_code)]
    fn expand_into(&self, tok: u16, out: &mut Vec<u16>) {
        if tok >= TOK_BPE_BASE {
            let idx = (tok - TOK_BPE_BASE) as usize;
            if idx < self.merges.len() {
                let (a, b) = self.merges[idx];
                self.expand_into(a, out);
                self.expand_into(b, out);
                return;
            }
        }
        out.push(tok);
    }

    /// Expand a token to a human-readable string, recursively unwrapping BPE merges.
    #[allow(dead_code)]
    pub fn expand_token(&self, tok: u16) -> String {
        expand_token_with(tok, &self.merges)
    }

    /// The number of merge rules in this table.
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// The merge pairs in order.  Merge `i` defines token `TOK_BPE_BASE + i`.
    #[allow(dead_code)]
    pub fn merges(&self) -> &[(u16, u16)] {
        &self.merges
    }
}
