//! Inputs of the trainer: word counts per language, and optional counts per source.

use crate::error::{Error, Result};
use std::path::Path;

/// The word counts of one text: one `word count` line per distinct word, in any order.
///
/// Words are pre-tokens as the text pipeline writes them: byte-level strings, so they never contain a space or a
/// line break. The trainer splits each word into its characters (one character per byte with a byte-level
/// pipeline). A word that appears on several lines counts the sum.
#[derive(Clone, Debug)]
pub struct WordCounts {
    pub(crate) name: String,
    pub(crate) text: String,
}

impl WordCounts {
    /// Read a word-count file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Ok(WordCounts { name: path.display().to_string(), text })
    }

    /// Word counts in the file format, already in memory. `name` is used in error messages.
    pub fn from_text(name: impl Into<String>, text: impl Into<String>) -> Self {
        WordCounts { name: name.into(), text: text.into() }
    }

    /// Word counts from (word, count) pairs.
    pub fn from_counts<'a>(name: impl Into<String>, counts: impl IntoIterator<Item = (&'a str, u64)>) -> Result<Self> {
        let name = name.into();
        let mut text = String::new();
        for (w, c) in counts {
            check_word(&name, w)?;
            text.push_str(w);
            text.push(' ');
            text.push_str(&c.to_string());
            text.push('\n');
        }
        Ok(WordCounts { name, text })
    }

    /// No words (a language without a dev text never chooses a merge).
    pub fn empty(name: impl Into<String>) -> Self {
        WordCounts { name: name.into(), text: String::new() }
    }

    /// The name used in error messages (the path for a file).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The counts in the file format.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Write the counts to a file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, &self.text).map_err(|e| Error::io(path, e))
    }
}

/// The counts of each word per source, for source-aware scores (`--sources`).
///
/// Format: a header line `#sources N`, then one line per word, `word s:n s:n ...`, where `s` is a source number
/// (0 <= s < N) and `n` the count of the word in that source. For every word, the counts over its sources must add
/// up to its count in the word counts of the same language.
#[derive(Clone, Debug)]
pub struct SourceCounts {
    pub(crate) name: String,
    pub(crate) text: String,
}

impl SourceCounts {
    /// Read a source-count file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Ok(SourceCounts { name: path.display().to_string(), text })
    }

    /// Source counts in the file format, already in memory.
    pub fn from_text(name: impl Into<String>, text: impl Into<String>) -> Self {
        SourceCounts { name: name.into(), text: text.into() }
    }

    /// The counts in the file format.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Write the counts to a file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, &self.text).map_err(|e| Error::io(path, e))
    }
}

/// One language (a column of counts): its training counts, its dev counts and how it is weighted.
#[derive(Clone, Debug)]
pub struct Language {
    /// A short name (for logs).
    pub name: String,
    /// Word counts of the training text.
    pub train: WordCounts,
    /// Word counts of the dev text. The parity rule compares the token counts of the dev texts of all languages, so
    /// the dev texts should be parallel (the same sentences in every language), for example FLORES+ dev.
    pub dev: WordCounts,
    /// Integer weight of the training counts (2 = the same as repeating the training text twice). With sources, it
    /// multiplies the source-aware score.
    pub weight: u32,
    /// Counts per source: the score of a pair in this language is then the sum over the sources of count^beta.
    pub sources: Option<SourceCounts>,
}

impl Language {
    /// A language with weight 1 and no sources.
    pub fn new(name: impl Into<String>, train: WordCounts, dev: WordCounts) -> Self {
        Language { name: name.into(), train, dev, weight: 1, sources: None }
    }
}

pub(crate) fn check_word(name: &str, w: &str) -> Result<()> {
    if w.is_empty() || w.contains([' ', '\n', '\r']) {
        return Err(Error::input(format!(
            "{name}: the word {w:?} is empty or has a space or a line break; word counts need a byte-level pipeline"
        )));
    }
    Ok(())
}
