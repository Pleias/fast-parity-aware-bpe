//! From raw text to word counts, and from merges to a Hugging Face `tokenizer.json` (feature `hf`).
//!
//! The text pipeline is the one of the written tokenizer: a normalizer, a pre-tokenizer that ends with byte-level
//! symbols (Hugging Face `ByteLevel`), the `ByteLevel` decoder, and a BPE model with the 256 byte symbols in its
//! vocabulary (so no text is ever unknown). The words of the counts are the pre-tokens of this pipeline.

use crate::bytes::byte_alphabet;
use crate::error::{Error, Result};
use crate::hash::{Fx, FxMap};
use crate::input::{check_word, SourceCounts, WordCounts};
use rayon::prelude::*;
use std::hash::Hasher;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::{NFC, NFKC};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, DecoderWrapper, NormalizerWrapper, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer,
};

/// The Unicode normalization of the text, before pre-tokenization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    Nfc,
    Nfkc,
    None,
}

/// How text is cut into pre-tokens (words) before BPE. Every choice ends with byte-level symbols.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreTokenization {
    /// The pre-tokenizer of Pleias' Baguettotron tokenizer experiments: letters of one script stay together, with at
    /// most one leading non-letter (for example a space); numbers in groups of `digits` digits (1 or 3, groups of
    /// three from the right); punctuation runs; line breaks always apart from other text.
    Script { digits: u8 },
    /// The GPT-2 pre-tokenizer (Hugging Face `ByteLevel` with its own regex, no prefix space).
    Gpt2,
    /// A custom split regex (Oniguruma syntax, as in Hugging Face `Split`, behavior "isolated"), then `ByteLevel`.
    Regex(String),
}

/// The text pipeline of the tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pipeline {
    pub normalization: Normalization,
    pub pre_tokenization: PreTokenization,
}

impl Default for Pipeline {
    /// NFC and the script pre-tokenizer with groups of three digits (the setup of Pleias' Baguettotron tokenizer
    /// experiments).
    fn default() -> Self {
        Pipeline { normalization: Normalization::Nfc, pre_tokenization: PreTokenization::Script { digits: 3 } }
    }
}

const LEAD: &str = r"[^\r\n\p{L}\p{N}\p{M}]?";
const SCRIPTS: [&str; 8] = [
    r"[\p{Latin}\p{M}]+",
    r"[\p{Greek}\p{M}]+",
    r"[\p{Cyrillic}\p{M}]+",
    r"[\p{Arabic}\p{M}]+",
    r"[\p{Devanagari}\p{M}]+",
    r"[\p{Hangul}\p{M}]+",
    r"[\p{Han}\p{Hiragana}\p{Katakana}\x{30FC}]+",
    r"[\p{L}\p{M}]+",
];
const REST: [&str; 4] = [r" ?[^\s\p{L}\p{N}\p{M}]+", r"[\r\n]+", r"[^\S\r\n]+(?!\S)", r"[^\S\r\n]+"];

/// The split regex of [`PreTokenization::Script`] (Oniguruma syntax).
pub fn script_regex(digits: u8) -> Result<String> {
    let digit = match digits {
        1 => r"\p{N}",
        3 => r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
        _ => return Err(Error::input(format!("digits must be 1 or 3, not {digits}"))),
    };
    let mut parts: Vec<String> = SCRIPTS.iter().map(|s| format!("{LEAD}{s}")).collect();
    parts.push(digit.to_string());
    parts.extend(REST.iter().map(|s| s.to_string()));
    Ok(parts.join("|"))
}

fn hf(e: impl std::fmt::Display) -> Error {
    Error::input(format!("tokenizers: {e}"))
}

impl Pipeline {
    /// The Hugging Face normalizer.
    pub fn normalizer(&self) -> Option<NormalizerWrapper> {
        match self.normalization {
            Normalization::Nfc => Some(NFC.into()),
            Normalization::Nfkc => Some(NFKC.into()),
            Normalization::None => None,
        }
    }

    /// The Hugging Face pre-tokenizer.
    pub fn pre_tokenizer(&self) -> Result<PreTokenizerWrapper> {
        let split = |r: &str| -> Result<PreTokenizerWrapper> {
            let s = Split::new(SplitPattern::Regex(r.to_string()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| Error::input(format!("bad split regex: {e}")))?;
            Ok(Sequence::new(vec![s.into(), ByteLevel::new(false, true, false).into()]).into())
        };
        match &self.pre_tokenization {
            PreTokenization::Script { digits } => split(&script_regex(*digits)?),
            PreTokenization::Regex(r) => split(r),
            PreTokenization::Gpt2 => Ok(ByteLevel::new(false, true, true).into()),
        }
    }

    /// The Hugging Face decoder.
    pub fn decoder(&self) -> DecoderWrapper {
        ByteLevelDecoder::default().into()
    }
}

/// Normalizes and pre-tokenizes text, with the objects built once.
pub struct PreTokenizerRun {
    normalizer: Option<NormalizerWrapper>,
    pre_tokenizer: PreTokenizerWrapper,
}

impl PreTokenizerRun {
    pub fn new(p: &Pipeline) -> Result<Self> {
        Ok(PreTokenizerRun { normalizer: p.normalizer(), pre_tokenizer: p.pre_tokenizer()? })
    }

    /// Call `f` with each pre-token (a byte-level string) of `text`.
    pub fn words(&self, text: &str, mut f: impl FnMut(&str)) -> Result<()> {
        use tokenizers::Normalizer;
        let mut s = PreTokenizedString::from(text);
        if let Some(n) = &self.normalizer {
            s.normalize(|x| n.normalize(x)).map_err(hf)?;
        }
        self.pre_tokenizer.pre_tokenize(&mut s).map_err(hf)?;
        for (w, _, _) in s.get_splits(OffsetReferential::Normalized, OffsetType::None) {
            if !w.is_empty() {
                f(w);
            }
        }
        Ok(())
    }
}

/// The format of an input text file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextFormat {
    /// Plain UTF-8 text. It is read in pieces cut at a line break followed by a character that is not white space,
    /// which does not change the pre-tokens of the built-in pre-tokenizers.
    Txt,
    /// JSON Lines: one JSON object per line, the text in a string field (one document per line).
    Jsonl,
}

impl TextFormat {
    /// `.jsonl` and `.json` files are JSON Lines, any other file plain text.
    pub fn of(path: &Path) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some("jsonl") | Some("json") => TextFormat::Jsonl,
            _ => TextFormat::Txt,
        }
    }
}

/// Options for reading text files.
#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// The field of the text in a JSON Lines file.
    pub text_field: String,
    /// The field of the source of a document in a JSON Lines file (for source-aware counts). Its values (strings
    /// or numbers) name the sources.
    pub source_field: Option<String>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions { text_field: "text".into(), source_field: None }
    }
}

/// The counts of one text file: words, and per source when a source field was read.
pub struct FileCounts {
    pub words: WordCounts,
    pub sources: Option<SourceCounts>,
    /// Bytes of text read.
    pub bytes: u64,
}

const NSH: usize = 64;
type WordMap = FxMap<String, (u64, Vec<(u32, u64)>)>;
/// A counted word: the word, its count, its (source, count) list.
type Entry = (String, u64, Vec<(u32, u64)>);

/// One parallel unit: some text, and its source (an index) if it has one.
type Doc<'a> = (std::borrow::Cow<'a, str>, Option<u32>);

/// Counts pre-tokens over many texts, in parallel, in 64 shards by hash of the word.
struct Tally {
    shards: Vec<Mutex<WordMap>>,
}

impl Tally {
    fn new() -> Self {
        Tally { shards: (0..NSH).map(|_| Mutex::new(FxMap::default())).collect() }
    }

    fn add_all(&self, run: &PreTokenizerRun, docs: &[Doc]) -> Result<()> {
        // groups of documents of about GROUP bytes, one group per task
        let mut groups = Vec::new();
        let (mut a, mut size) = (0, 0);
        for (i, d) in docs.iter().enumerate() {
            size += d.0.len();
            if size >= GROUP || i + 1 == docs.len() {
                groups.push(a..i + 1);
                a = i + 1;
                size = 0;
            }
        }
        groups.into_par_iter().try_for_each(|g| {
            let mut local: FxMap<String, u64> = FxMap::default();
            let mut by_src: Vec<(String, u32, u64)> = Vec::new();
            for (text, src) in &docs[g] {
                let mut doc: FxMap<String, u64> = FxMap::default();
                let m = if src.is_some() { &mut doc } else { &mut local };
                run.words(text, |w| match m.get_mut(w) {
                    Some(n) => *n += 1,
                    None => {
                        m.insert(w.to_string(), 1);
                    }
                })?;
                if let Some(s) = src {
                    by_src.extend(doc.into_iter().map(|(w, n)| (w, *s, n)));
                }
            }
            let mut parts: Vec<Vec<(String, Option<u32>, u64)>> = vec![Vec::new(); NSH];
            for (w, n) in local {
                parts[shard(&w)].push((w, None, n));
            }
            for (w, s, n) in by_src {
                parts[shard(&w)].push((w, Some(s), n));
            }
            for (i, part) in parts.into_iter().enumerate() {
                if part.is_empty() {
                    continue;
                }
                let mut m = self.shards[i].lock().expect("a counting thread panicked");
                for (w, s, n) in part {
                    let e = m.entry(w).or_default();
                    e.0 += n;
                    if let Some(s) = s {
                        e.1.push((s, n));
                    }
                }
            }
            Ok(())
        })
    }
}

fn shard(w: &str) -> usize {
    let mut h = Fx::default();
    h.write(w.as_bytes());
    (h.finish() >> 58) as usize
}

/// Is `i` a safe place to cut plain text: right after a line break, before a character that is not white space?
fn safe_cut(b: &[u8], i: usize) -> bool {
    if i == 0 || i >= b.len() || b[i - 1] != b'\n' {
        return false;
    }
    let end = (i + 4).min(b.len());
    let next = match std::str::from_utf8(&b[i..end]) {
        Ok(s) => s.chars().next(),
        Err(e) if e.valid_up_to() > 0 => {
            std::str::from_utf8(&b[i..i + e.valid_up_to()]).ok().and_then(|s| s.chars().next())
        }
        Err(_) => None,
    };
    next.is_some_and(|c| !c.is_whitespace())
}

/// The last safe cut of plain text in `b` at or before `max`, at or after `min`.
fn last_cut(b: &[u8], min: usize, max: usize, txt: bool) -> Option<usize> {
    let mut i = max.min(b.len());
    while i > min {
        if b[i - 1] == b'\n' && (!txt || safe_cut(b, i)) {
            return Some(i);
        }
        i -= 1;
    }
    None
}

const BLOCK: usize = 64 << 20;
/// Size of a piece of plain text, and of a group of documents, for one task.
const PIECE: usize = 256 << 10;
const GROUP: usize = 256 << 10;

/// Count the pre-tokens of a text file (`.txt` or `.jsonl`).
pub fn count_file(path: &Path, run: &PreTokenizerRun, opts: &ReadOptions) -> Result<FileCounts> {
    let format = TextFormat::of(path);
    let name = path.display().to_string();
    if format == TextFormat::Txt && opts.source_field.is_some() {
        return Err(Error::input(format!("{name}: a source field needs a JSON Lines file (.jsonl)")));
    }
    let mut f = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
    let tally = Tally::new();
    let mut src_ids: FxMap<String, u32> = FxMap::default();
    let mut buf: Vec<u8> = Vec::new();
    let mut eof = false;
    let mut line0 = 0usize; // lines before `buf`
    let mut bytes = 0u64;
    let txt = format == TextFormat::Txt;
    loop {
        if !eof {
            // read one more block
            let start = buf.len();
            buf.resize(start + BLOCK, 0);
            let mut filled = start;
            while filled < buf.len() {
                let n = f.read(&mut buf[filled..]).map_err(|e| Error::io(path, e))?;
                if n == 0 {
                    eof = true;
                    break;
                }
                filled += n;
            }
            buf.truncate(filled);
        }
        if buf.is_empty() {
            break;
        }
        // the part to process now: up to a safe cut (all of it at the end of the file)
        let upto = if eof { buf.len() } else { last_cut(&buf, 0, buf.len(), txt).unwrap_or(0) };
        if upto == 0 {
            continue; // no safe cut yet: read more
        }
        let text = std::str::from_utf8(&buf[..upto])
            .map_err(|e| Error::input(format!("{name}: not UTF-8 after byte {}", bytes + e.valid_up_to() as u64)))?;
        let docs: Vec<Doc> = if txt {
            let mut docs = Vec::new();
            let mut a = 0;
            while a < text.len() {
                let b = if text.len() - a <= PIECE {
                    text.len()
                } else {
                    let want = a + PIECE;
                    let fwd = (want..text.len()).find(|&i| safe_cut(text.as_bytes(), i));
                    fwd.unwrap_or(text.len())
                };
                docs.push((std::borrow::Cow::Borrowed(&text[a..b]), None));
                a = b;
            }
            docs
        } else {
            let mut docs = Vec::new();
            for (j, line) in text.split('\n').enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let at = || format!("{name}:{}", line0 + j + 1);
                let v: serde_json::Value =
                    serde_json::from_str(line).map_err(|e| Error::input(format!("{}: bad JSON: {e}", at())))?;
                let t = match v.get(&opts.text_field) {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(serde_json::Value::Null) | None => {
                        return Err(Error::input(format!("{}: no string field {:?}", at(), opts.text_field)))
                    }
                    Some(_) => {
                        return Err(Error::input(format!("{}: field {:?} is not a string", at(), opts.text_field)))
                    }
                };
                let src = match &opts.source_field {
                    None => None,
                    Some(sf) => {
                        let key = match v.get(sf) {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(x @ serde_json::Value::Number(_)) => x.to_string(),
                            _ => return Err(Error::input(format!("{}: no string or number field {sf:?}", at()))),
                        };
                        let n = src_ids.len() as u32;
                        Some(*src_ids.entry(key).or_insert(n))
                    }
                };
                docs.push((std::borrow::Cow::Owned(t), src));
            }
            docs
        };
        tally.add_all(run, &docs)?;
        drop(docs);
        line0 += text.matches('\n').count();
        bytes += upto as u64;
        buf.drain(..upto);
    }
    let mut all: Vec<Entry> = Vec::new();
    for m in tally.shards {
        all.extend(m.into_inner().expect("a counting thread panicked").into_iter().map(|(w, (n, s))| (w, n, s)));
    }
    all.par_sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (w, _, _) in &all {
        check_word(&name, w)?;
    }
    let words = WordCounts::from_counts(name.clone(), all.iter().map(|(w, n, _)| (w.as_str(), *n)))?;
    let sources = if opts.source_field.is_some() {
        let mut text = format!("#sources {}\n", src_ids.len());
        for (w, _, s) in &mut all {
            s.sort_unstable();
            let mut merged: Vec<(u32, u64)> = Vec::with_capacity(s.len());
            for &(a, n) in s.iter() {
                match merged.last_mut() {
                    Some(x) if x.0 == a => x.1 += n,
                    _ => merged.push((a, n)),
                }
            }
            text.push_str(w);
            for (a, n) in merged {
                if n > u32::MAX as u64 {
                    return Err(Error::input(format!("{name}: {w:?} occurs more than 2^32 times in one source")));
                }
                text.push_str(&format!(" {a}:{n}"));
            }
            text.push('\n');
        }
        Some(SourceCounts::from_text(format!("{name} (sources)"), text))
    } else {
        None
    };
    Ok(FileCounts { words, sources, bytes })
}

/// Facts about a written tokenizer.
pub struct Written {
    pub vocab_size: usize,
    pub merges: usize,
}

/// Build a Hugging Face tokenizer from byte-level merges: special tokens first (ids 0..), then the 256 byte
/// symbols (sorted by code point), then one id per new merged token in merge order. Two merges can make the same
/// token; it then has one id. With `vocab_size`, the merge list stops when the vocabulary has that size.
pub fn build_tokenizer(
    merges: &[(String, String)],
    special_tokens: &[String],
    pipeline: &Pipeline,
    vocab_size: Option<usize>,
) -> Result<(Tokenizer, Written)> {
    let mut vocab: FxMap<String, u32> = FxMap::default();
    let add = |vocab: &mut FxMap<String, u32>, t: String| -> bool {
        let n = vocab.len() as u32;
        let new = !vocab.contains_key(&t);
        vocab.entry(t).or_insert(n);
        new
    };
    for t in special_tokens {
        if !add(&mut vocab, t.clone()) {
            return Err(Error::input(format!("the special token {t:?} is given twice")));
        }
    }
    for c in byte_alphabet() {
        if !add(&mut vocab, c.to_string()) {
            return Err(Error::input(format!("the special token {c:?} is a byte symbol")));
        }
    }
    let mut kept: Vec<(String, String)> = Vec::new();
    for (a, b) in merges {
        if !vocab.contains_key(a) || !vocab.contains_key(b) {
            return Err(Error::input(format!("the merge {a:?} {b:?} uses a token that no earlier merge makes")));
        }
        let t = format!("{a}{b}");
        if vocab_size.is_some_and(|n| vocab.len() >= n) && !vocab.contains_key(&t) {
            break;
        }
        add(&mut vocab, t);
        kept.push((a.clone(), b.clone()));
    }
    let vocab_size = vocab.len();
    let n_merges = kept.len();
    let vocab: ahash::AHashMap<String, u32> = vocab.into_iter().collect();
    let bpe = BPE::builder().vocab_and_merges(vocab, kept).build().map_err(hf)?;
    let mut tok = Tokenizer::new(bpe);
    tok.with_normalizer(pipeline.normalizer()).map_err(hf)?;
    tok.with_pre_tokenizer(Some(pipeline.pre_tokenizer()?));
    tok.with_decoder(Some(pipeline.decoder()));
    let specials: Vec<AddedToken> =
        special_tokens.iter().map(|t| AddedToken::from(t.clone(), true).normalized(false)).collect();
    tok.add_special_tokens(specials).map_err(hf)?;
    Ok((tok, Written { vocab_size, merges: n_merges }))
}

/// Write `tokenizer.json`, and a `tokenizer_config.json` that lets `transformers.AutoTokenizer` load the folder.
pub fn write_tokenizer(
    dir: &Path,
    merges: &[(String, String)],
    special_tokens: &[String],
    pipeline: &Pipeline,
    vocab_size: Option<usize>,
) -> Result<Written> {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
    let (tok, written) = build_tokenizer(merges, special_tokens, pipeline, vocab_size)?;
    let path = dir.join("tokenizer.json");
    tok.save(&path, true).map_err(|e| Error::input(format!("{}: {e}", path.display())))?;
    let config = serde_json::json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "clean_up_tokenization_spaces": false,
        "model_max_length": 1_000_000_000_000_000_000u64,
    });
    let cpath = dir.join("tokenizer_config.json");
    let body = serde_json::to_string_pretty(&config).expect("valid JSON") + "\n";
    std::fs::write(&cpath, body).map_err(|e| Error::io(&cpath, e))?;
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_regex_matches_the_python_definition() {
        // split_pattern(3, "script") of the Baguettotron tokenizer training code
        let want = r"[^\r\n\p{L}\p{N}\p{M}]?[\p{Latin}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Greek}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Cyrillic}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Arabic}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Devanagari}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Hangul}\p{M}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{Han}\p{Hiragana}\p{Katakana}\x{30FC}]+|[^\r\n\p{L}\p{N}\p{M}]?[\p{L}\p{M}]+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}\p{M}]+|[\r\n]+|[^\S\r\n]+(?!\S)|[^\S\r\n]+";
        assert_eq!(script_regex(3).unwrap(), want);
        assert!(script_regex(2).is_err());
    }

    #[test]
    fn pre_tokens_of_the_script_pipeline() {
        let run = PreTokenizerRun::new(&Pipeline::default()).unwrap();
        let mut v = Vec::new();
        run.words("Hello world 1234567\n\nΓειά", |w| v.push(w.to_string())).unwrap();
        assert_eq!(v, ["Hello", "Ġworld", "Ġ", "1", "234", "567", "ĊĊ", "ÎĵÎµÎ¹Î¬"]);
    }

    #[test]
    fn safe_cuts() {
        let b = "a\nb\n\nc\n d".as_bytes();
        let cuts: Vec<usize> = (0..=b.len()).filter(|&i| safe_cut(b, i)).collect();
        assert_eq!(cuts, [2, 5]);
    }
}
