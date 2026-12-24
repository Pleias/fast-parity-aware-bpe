//! Fast parity-aware BPE.
//!
//! Parity-aware BPE (Foroutan et al., ACL 2026) learns BPE merges on several languages at once. At each step, the
//! language whose dev text currently has the most tokens chooses the merge: its most frequent pair is merged in
//! every language. So the languages get a more equal token cost. This crate is a fast trainer for it, with the
//! variants of the paper (base, moving window), global merges first (a hybrid of BPE and parity-aware BPE), a
//! whole-characters rule, training weights per language and source-aware counts.
//!
//! The trainer works on word counts ([`WordCounts`]): one `word count` line per pre-token. With the `hf` feature
//! (on by default), [`pipeline`] makes them from raw text with a Hugging Face normalizer and pre-tokenizer, and writes
//! the merges as a Hugging Face `tokenizer.json`.
//!
//! ```no_run
//! use fast_parity_aware_bpe::{train, Config, Language, WordCounts};
//!
//! let langs = vec![
//!     Language::new("en", WordCounts::from_file("en.train.counts")?, WordCounts::from_file("en.dev.counts")?),
//!     Language::new("fr", WordCounts::from_file("fr.train.counts")?, WordCounts::from_file("fr.dev.counts")?),
//! ];
//! let trained = train(&langs, &Config { merges: 1000, ..Config::default() })?;
//! trained.write_merges(&mut std::fs::File::create("merges.txt").unwrap()).unwrap();
//! # Ok::<(), fast_parity_aware_bpe::Error>(())
//! ```

mod bytes;
mod corpus;
mod error;
mod hash;
mod input;
mod trainer;

#[cfg(feature = "hf")]
pub mod pipeline;

pub use bytes::byte_alphabet;
pub use corpus::MAX_LANGUAGES;
pub use error::{Error, Result};
pub use input::{Language, SourceCounts, WordCounts};
pub use trainer::{train, Chooser, Config, Merge, Stop, Trained, Variant};
