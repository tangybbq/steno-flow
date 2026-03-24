//! Exercise file reader.
//!
//! Exercise files live in a directory (e.g. `~/steno/steno-drill/phoenix/`) and contain entries
//! of the form:
//!
//! ```text
//! Exercise title
//!
//! 'translation': STROKE/STROKE/...
//! ```
//!
//! `ExerciseReader` iterates over every `(Vec<Stroke>, String)` entry across all files in a
//! directory, in sorted filename order, skipping header lines and blank lines automatically.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use bbq_steno::Stroke;

/// Iterates over every exercise entry in every file of a directory.
///
/// Each item is `(strokes, translation)` where `strokes` is the ordered list of steno strokes
/// for that entry and `translation` is the text string.
pub struct ExerciseReader {
    entries: Vec<(Vec<Stroke>, String)>,
}

impl ExerciseReader {
    /// Build an `ExerciseReader` from all files in `dir`, sorted by filename.
    ///
    /// Returns an error if the directory cannot be read, a file cannot be read, or a stroke
    /// string is invalid.
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();

        let mut paths: Vec<_> = fs::read_dir(dir)
            .with_context(|| format!("reading directory {}", dir.display()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        paths.sort();

        let mut entries = Vec::new();
        for path in &paths {
            let content = fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?;
            for line in content.lines() {
                let line = line.trim();

                // Entry lines look like: 'translation': STROKE/STROKE/...
                // The translation starts at index 1 (after the opening quote).
                if !line.starts_with('\'') {
                    continue;
                }
                let Some(colon_pos) = line.find("': ") else {
                    continue;
                };
                let translation = line[1..colon_pos].to_string();
                let stroke_part = &line[colon_pos + 3..];

                let strokes = stroke_part
                    .split('/')
                    .map(|s| {
                        Stroke::from_text(s.trim()).map_err(|e| {
                            anyhow::anyhow!(
                                "Invalid stroke {:?} in {}: {:?}",
                                s,
                                path.display(),
                                e
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;

                entries.push((strokes, translation));
            }
        }

        Ok(ExerciseReader { entries })
    }
}

impl IntoIterator for ExerciseReader {
    type Item = (Vec<Stroke>, String);
    type IntoIter = std::vec::IntoIter<Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}
