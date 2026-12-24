//! `pafast`: train parity-aware BPE tokenizers from the command line.

use clap::{Args, Parser, Subcommand, ValueEnum};
use fast_parity_aware_bpe::pipeline::{
    count_file, write_tokenizer, FileCounts, Normalization, Pipeline, PreTokenization, PreTokenizerRun, ReadOptions,
};
use fast_parity_aware_bpe::{
    train, Chooser, Config, Error, Language, Result, SourceCounts, Stop, Trained, Variant, WordCounts,
};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "pafast",
    version,
    about = "Fast parity-aware BPE: multilingual BPE tokenizers with a more equal token cost per language",
    long_about = "Fast parity-aware BPE: multilingual BPE tokenizers with a more equal token cost per language.\n\n\
        Parity-aware BPE (Foroutan et al., ACL 2026) learns merges on several languages at once: at each step, the \
        language whose dev text has the most tokens chooses the merge. Start with `pafast train`; it goes from text \
        files to a Hugging Face tokenizer.json.",
    after_help = "Example:\n  pafast train --train en.txt fr.txt hi.jsonl --dev en.dev.txt fr.dev.txt hi.dev.txt \\\n      \
        --vocab-size 65536 --out my-tokenizer/"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train a tokenizer from text files (one per language) and write tokenizer.json
    Train(TrainArgs),
    /// Count the words (pre-tokens) of text files, in the input format of `learn`
    Count(CountArgs),
    /// Learn merges from word-count files (the low-level trainer)
    Learn(LearnArgs),
    /// Write tokenizer.json from a merges.txt
    Export(ExportArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum NormArg {
    Nfc,
    Nfkc,
    None,
}

#[derive(Clone, Copy, ValueEnum)]
enum PreArg {
    /// letters of one script together, numbers in digit groups, line breaks apart (as in Pleias' Baguettotron
    /// tokenizers)
    Script,
    /// the GPT-2 regex of Hugging Face ByteLevel
    Gpt2,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum VariantArg {
    /// the language with the most dev tokens chooses (the paper's rule)
    Base,
    /// as base, but a language that chose too often in the last merges is skipped
    Window,
}

/// The text pipeline. Use the same options for `count` and `export` as for the tokenizer you want.
#[derive(Args, Clone)]
struct PipelineArgs {
    /// Unicode normalization of the text
    #[arg(long, value_enum, default_value = "nfc")]
    normalizer: NormArg,
    /// Pre-tokenizer: how text is cut into words before BPE (always followed by byte-level symbols)
    #[arg(long, value_enum, default_value = "script")]
    pre_tokenizer: PreArg,
    /// Digits per number group of the script pre-tokenizer (1, or 3: groups of three from the right)
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=3))]
    digits: u8,
    /// A custom split regex (Oniguruma syntax, Hugging Face Split "isolated"), instead of --pre-tokenizer
    #[arg(long, value_name = "REGEX")]
    split_regex: Option<String>,
}

impl PipelineArgs {
    fn pipeline(&self) -> Pipeline {
        let normalization = match self.normalizer {
            NormArg::Nfc => Normalization::Nfc,
            NormArg::Nfkc => Normalization::Nfkc,
            NormArg::None => Normalization::None,
        };
        let pre_tokenization = match (&self.split_regex, self.pre_tokenizer) {
            (Some(r), _) => PreTokenization::Regex(r.clone()),
            (None, PreArg::Script) => PreTokenization::Script { digits: self.digits },
            (None, PreArg::Gpt2) => PreTokenization::Gpt2,
        };
        Pipeline { normalization, pre_tokenization }
    }
}

/// How the trainer chooses merges (shared by `train` and `learn`).
#[derive(Args, Clone)]
struct RuleArgs {
    /// The first N merges are plain BPE merges on all languages together, then parity-aware merges (a hybrid)
    #[arg(long, default_value_t = 0, value_name = "N")]
    global_merges: usize,
    /// Parity rule
    #[arg(long, value_enum, default_value = "base")]
    variant: VariantArg,
    /// Window variant: the number of recent merges to look at
    #[arg(long, default_value_t = 100, value_name = "N")]
    window_size: usize,
    /// Window variant: a language may choose at most alpha / (number of languages) of the window (alpha / (number of
    /// languages + 1) with --global-merges, as in the original code)
    #[arg(long, default_value_t = 2.0)]
    alpha: f64,
    /// Stop when the best pair of the choosing language occurs fewer times than this
    #[arg(long, default_value_t = 2, value_name = "N")]
    min_frequency: i64,
    /// Integer weight of each language's training counts, one per --train file (2 = the text counts twice)
    #[arg(long, num_args = 1.., value_name = "W")]
    train_weight: Vec<u32>,
    /// Source-aware scores: the power of the count in each source
    #[arg(long, default_value_t = 0.75)]
    beta: f64,
    /// Threads (0: all cores)
    #[arg(long, default_value_t = 0, value_name = "N")]
    threads: usize,
    /// Merges with at least this many occurrences run in parallel (for tests: the merges do not change)
    #[arg(long, default_value_t = 20_000, hide = true)]
    parallel_threshold: usize,
}

#[derive(Args)]
#[command(after_help = "Input: .txt files (plain text) or .jsonl files (one JSON object per line, the text in \
    --text-field). The dev texts should be parallel across languages (the same sentences translated), for example \
    FLORES+ dev.\n\nOutput in --out: tokenizer.json and tokenizer_config.json (load the folder with \
    transformers.AutoTokenizer), merges.txt, trace.tsv (the language that chose each merge) and train_info.json.")]
struct TrainArgs {
    /// Training text, one file per language
    #[arg(long, num_args = 1.., required = true, value_name = "FILE")]
    train: Vec<PathBuf>,
    /// Dev text, one file per language, in the same order as --train (not needed with --bpe)
    #[arg(long, num_args = 1.., value_name = "FILE")]
    dev: Vec<PathBuf>,
    /// Output folder
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Vocabulary size, with the 256 byte symbols and the special tokens
    #[arg(long, default_value_t = 65_536, value_name = "N")]
    vocab_size: usize,
    /// Special tokens, at the start of the vocabulary (ids 0, 1, ...)
    #[arg(long, num_args = 1.., value_name = "TOKEN")]
    special_tokens: Vec<String>,
    /// Plain BPE on all languages together (every merge global; no dev text needed)
    #[arg(long, conflicts_with = "global_merges")]
    bpe: bool,
    /// Allow merges across partial characters (by default, a merge gives whole UTF-8 characters, or a prefix of one
    /// character, so partial characters never join other text)
    #[arg(long)]
    no_whole_chars: bool,
    /// JSON Lines: the field of each document that names its source (repository, site, book...). Turns on
    /// source-aware scores for the .jsonl files: a pair must be frequent in many sources, not in one large one
    #[arg(long, value_name = "FIELD")]
    source_field: Option<String>,
    /// JSON Lines: the field of the text
    #[arg(long, default_value = "text", value_name = "FIELD")]
    text_field: String,
    /// Also write the word counts to the folder counts/ in --out, for `pafast learn`
    #[arg(long)]
    save_counts: bool,
    /// Print no progress
    #[arg(long, short)]
    quiet: bool,
    #[command(flatten)]
    rule: RuleArgs,
    #[command(flatten)]
    pipeline: PipelineArgs,
}

#[derive(Args)]
#[command(after_help = "Writes <out-dir>/<name>.counts.txt for each input (and <name>.sources.txt with \
    --source-field): one `word count` line per word, most frequent first.")]
struct CountArgs {
    /// Text files (.txt or .jsonl)
    #[arg(required = true, value_name = "FILE")]
    inputs: Vec<PathBuf>,
    /// Output folder
    #[arg(long, value_name = "DIR")]
    out_dir: PathBuf,
    /// JSON Lines: the field of the text
    #[arg(long, default_value = "text", value_name = "FIELD")]
    text_field: String,
    /// JSON Lines: the field that names the source of each document (writes source counts too)
    #[arg(long, value_name = "FIELD")]
    source_field: Option<String>,
    /// Threads (0: all cores)
    #[arg(long, default_value_t = 0, value_name = "N")]
    threads: usize,
    #[command(flatten)]
    pipeline: PipelineArgs,
}

#[derive(Args)]
#[command(after_help = "Word-count files: one `word count` line per word (the output of `pafast count`). Source \
    files (--sources): a line `#sources N`, then `word s:n s:n ...` lines (count n in source s < N); the counts of \
    a word over its sources must add up to its count. The merges are written as merges.txt (`#version: 0.2`, then \
    `left right` lines).")]
struct LearnArgs {
    /// Training word counts, one file per language
    #[arg(long, num_args = 1.., required = true, value_name = "FILE")]
    train: Vec<PathBuf>,
    /// Dev word counts, one file per language, in the same order (an empty file: the language never chooses)
    #[arg(long, num_args = 1.., required = true, value_name = "FILE")]
    dev: Vec<PathBuf>,
    /// Output merges.txt
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
    /// Number of merges
    #[arg(long, value_name = "N")]
    merges: usize,
    /// Stop when this many distinct new tokens exist (two merges can make the same token)
    #[arg(long, value_name = "N")]
    max_new_tokens: Option<usize>,
    /// Merge only into whole UTF-8 characters, or into a prefix of one character
    #[arg(long)]
    whole_chars: bool,
    /// Source counts per language ("-" for a language with raw counts), for source-aware scores
    #[arg(long, num_args = 1.., value_name = "FILE")]
    sources: Vec<String>,
    /// Write `step<TAB>column<TAB>score` per merge (column = language index, or the number of languages for a
    /// global merge)
    #[arg(long, value_name = "FILE")]
    trace: Option<PathBuf>,
    /// Print progress every N merges (0: quiet)
    #[arg(long, default_value_t = 1000, value_name = "N")]
    log_every: usize,
    #[command(flatten)]
    rule: RuleArgs,
}

#[derive(Args)]
struct ExportArgs {
    /// merges.txt (from `pafast learn`)
    #[arg(long, value_name = "FILE")]
    merges: PathBuf,
    /// Output folder
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Stop the merge list when the vocabulary has this size
    #[arg(long, value_name = "N")]
    vocab_size: Option<usize>,
    /// Special tokens, at the start of the vocabulary
    #[arg(long, num_args = 1.., value_name = "TOKEN")]
    special_tokens: Vec<String>,
    #[command(flatten)]
    pipeline: PipelineArgs,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::Train(a) => cmd_train(a),
        Command::Count(a) => cmd_count(a),
        Command::Learn(a) => cmd_learn(a),
        Command::Export(a) => cmd_export(a),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn threads(n: usize) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| Error::Input(format!("could not start {n} threads: {e}")))
}

fn config(rule: &RuleArgs, merges: usize) -> Config {
    Config {
        merges,
        global_merges: rule.global_merges,
        variant: match rule.variant {
            VariantArg::Base => Variant::Base,
            VariantArg::Window => Variant::Window { window: rule.window_size, alpha: rule.alpha },
        },
        min_frequency: rule.min_frequency,
        beta: rule.beta,
        threads: rule.threads,
        parallel_threshold: rule.parallel_threshold,
        ..Config::default()
    }
}

fn weights(rule: &RuleArgs, n: usize) -> Result<Vec<u32>> {
    if rule.train_weight.is_empty() {
        return Ok(vec![1; n]);
    }
    if rule.train_weight.len() != n || rule.train_weight.contains(&0) {
        return Err(Error::Input(format!(
            "--train-weight needs one integer >= 1 per training file ({n}), got {:?}",
            rule.train_weight
        )));
    }
    Ok(rule.train_weight.clone())
}

fn stem(p: &Path) -> String {
    let s = p.file_name().and_then(|x| x.to_str()).unwrap_or("text");
    s.split('.').next().filter(|x| !x.is_empty()).unwrap_or(s).to_string()
}

fn create(path: &Path) -> Result<BufWriter<std::fs::File>> {
    std::fs::File::create(path).map(BufWriter::new).map_err(|e| Error::Io { path: path.into(), source: e })
}

fn io_at(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::Io { path: path.into(), source: e }
}

fn write_outputs(trained: &Trained, merges_path: &Path, trace_path: Option<&Path>) -> Result<()> {
    let mut w = create(merges_path)?;
    trained.write_merges(&mut w).and_then(|_| w.flush()).map_err(io_at(merges_path))?;
    if let Some(t) = trace_path {
        let mut w = create(t)?;
        trained.write_trace(&mut w).and_then(|_| w.flush()).map_err(io_at(t))?;
    }
    Ok(())
}

fn by_chooser(trained: &Trained, names: &[String]) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for (i, n) in names.iter().enumerate() {
        let c = trained.merges.iter().filter(|x| x.chooser == Chooser::Language(i)).count();
        m.insert(n.clone(), c.into());
    }
    let g = trained.merges.iter().filter(|x| x.chooser == Chooser::Global).count();
    m.insert("global".into(), g.into());
    m.into()
}

fn stop_text(s: Stop, names: &[String]) -> String {
    match s {
        Stop::Merges => "merge count reached".into(),
        Stop::NewTokens => "vocabulary size reached".into(),
        Stop::MinFrequency(Chooser::Global) => "no global pair with --min-frequency".into(),
        Stop::MinFrequency(Chooser::Language(l)) => format!("no pair with --min-frequency for {}", names[l]),
    }
}

fn cmd_train(a: TrainArgs) -> Result<()> {
    let t0 = Instant::now();
    threads(a.rule.threads)?;
    let n = a.train.len();
    if !a.bpe && a.dev.len() != n {
        return Err(Error::Input(format!(
            "--dev needs one file per --train file ({n} training files, {} dev files); use --bpe for plain BPE \
             without dev texts",
            a.dev.len()
        )));
    }
    if a.bpe && !a.dev.is_empty() && a.dev.len() != n {
        return Err(Error::Input("--dev needs one file per --train file".into()));
    }
    let base = 256 + a.special_tokens.len();
    if a.vocab_size <= base {
        return Err(Error::Input(format!("--vocab-size must be larger than {base} (bytes and special tokens)")));
    }
    let w = weights(&a.rule, n)?;
    let pipeline = a.pipeline.pipeline();
    let run = PreTokenizerRun::new(&pipeline)?;
    let names: Vec<String> = a.train.iter().map(|p| stem(p)).collect();
    let say = |s: String| {
        if !a.quiet {
            eprintln!("{s}");
        }
    };
    let read = ReadOptions { text_field: a.text_field.clone(), source_field: a.source_field.clone() };
    let read_dev = ReadOptions { text_field: a.text_field.clone(), source_field: None };
    let mut langs = Vec::with_capacity(n);
    let mut info_langs = Vec::new();
    for i in 0..n {
        let t1 = Instant::now();
        let src_here = a.source_field.is_some()
            && fast_parity_aware_bpe::pipeline::TextFormat::of(&a.train[i])
                == fast_parity_aware_bpe::pipeline::TextFormat::Jsonl;
        let opts = if src_here { &read } else { &read_dev };
        let tc: FileCounts = count_file(&a.train[i], &run, opts)?;
        let dc = match a.dev.get(i) {
            Some(d) => Some(count_file(d, &run, &read_dev)?),
            None => None,
        };
        say(format!(
            "counted {}: {:.1} MB of training text, {:.1} MB of dev text in {:.1} s",
            names[i],
            tc.bytes as f64 / 1e6,
            dc.as_ref().map_or(0.0, |d| d.bytes as f64 / 1e6),
            t1.elapsed().as_secs_f64()
        ));
        info_langs.push(serde_json::json!({
            "name": names[i],
            "train": a.train[i].display().to_string(),
            "dev": a.dev.get(i).map(|d| d.display().to_string()),
            "train_bytes": tc.bytes,
            "dev_bytes": dc.as_ref().map(|d| d.bytes),
            "weight": w[i],
            "sources": tc.sources.is_some(),
        }));
        if a.save_counts {
            let dir = a.out.join("counts");
            std::fs::create_dir_all(&dir).map_err(io_at(&dir))?;
            tc.words.write(dir.join(format!("{}.train.counts.txt", names[i])))?;
            if let Some(s) = &tc.sources {
                s.write(dir.join(format!("{}.train.sources.txt", names[i])))?;
            }
            if let Some(d) = &dc {
                d.words.write(dir.join(format!("{}.dev.counts.txt", names[i])))?;
            }
        }
        let dev = dc.map(|d| d.words).unwrap_or_else(|| WordCounts::empty(format!("{} (no dev text)", names[i])));
        langs.push(Language { name: names[i].clone(), train: tc.words, dev, weight: w[i], sources: tc.sources });
    }
    let t_count = t0.elapsed().as_secs_f64();
    let mut cfg = config(&a.rule, usize::MAX);
    if a.bpe {
        cfg.global_merges = usize::MAX;
    }
    cfg.max_new_tokens = Some(a.vocab_size - base);
    cfg.whole_chars = !a.no_whole_chars;
    cfg.log_every = if a.quiet { 0 } else { 10_000 };
    let trained = train(&langs, &cfg)?;
    drop(langs);
    std::fs::create_dir_all(&a.out).map_err(io_at(&a.out))?;
    write_outputs(&trained, &a.out.join("merges.txt"), Some(&a.out.join("trace.tsv")))?;
    let written = write_tokenizer(&a.out, &trained.pairs(), &a.special_tokens, &pipeline, Some(a.vocab_size))?;
    let info = serde_json::json!({
        "trainer": format!("fast-parity-aware-bpe {}", env!("CARGO_PKG_VERSION")),
        "languages": info_langs,
        "vocab_size": written.vocab_size,
        "vocab_size_asked": a.vocab_size,
        "merges": written.merges,
        "special_tokens": a.special_tokens,
        "global_merges": if a.bpe { "all".into() } else { serde_json::Value::from(a.rule.global_merges) },
        "variant": match cfg.variant {
            Variant::Base => "base".to_string(),
            Variant::Window { window, alpha } => format!("window (size {window}, alpha {alpha})"),
        },
        "min_frequency": a.rule.min_frequency,
        "whole_chars": cfg.whole_chars,
        "source_field": a.source_field,
        "beta": a.source_field.as_ref().map(|_| a.rule.beta),
        "pipeline": format!("{pipeline:?}"),
        "merges_by_chooser": by_chooser(&trained, &names),
        "stop": stop_text(trained.stop, &names),
        "seconds": { "count": t_count, "train": trained.seconds, "total": t0.elapsed().as_secs_f64() },
    });
    let ipath = a.out.join("train_info.json");
    std::fs::write(&ipath, serde_json::to_string_pretty(&info).expect("valid JSON") + "\n").map_err(io_at(&ipath))?;
    if written.vocab_size < a.vocab_size {
        eprintln!(
            "warning: the vocabulary has {} entries, not {} ({})",
            written.vocab_size,
            a.vocab_size,
            stop_text(trained.stop, &names)
        );
    }
    say(format!(
        "wrote {} (vocabulary {}, {} merges) in {:.1} s",
        a.out.join("tokenizer.json").display(),
        written.vocab_size,
        written.merges,
        t0.elapsed().as_secs_f64()
    ));
    Ok(())
}

fn cmd_count(a: CountArgs) -> Result<()> {
    threads(a.threads)?;
    let run = PreTokenizerRun::new(&a.pipeline.pipeline())?;
    std::fs::create_dir_all(&a.out_dir).map_err(io_at(&a.out_dir))?;
    for p in &a.inputs {
        let t0 = Instant::now();
        let jsonl =
            fast_parity_aware_bpe::pipeline::TextFormat::of(p) == fast_parity_aware_bpe::pipeline::TextFormat::Jsonl;
        let opts = ReadOptions {
            text_field: a.text_field.clone(),
            source_field: if jsonl { a.source_field.clone() } else { None },
        };
        let c = count_file(p, &run, &opts)?;
        let name = stem(p);
        let out = a.out_dir.join(format!("{name}.counts.txt"));
        c.words.write(&out)?;
        if let Some(s) = &c.sources {
            s.write(a.out_dir.join(format!("{name}.sources.txt")))?;
        }
        eprintln!(
            "{}: {:.1} MB -> {} in {:.1} s",
            p.display(),
            c.bytes as f64 / 1e6,
            out.display(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn cmd_learn(a: LearnArgs) -> Result<()> {
    let n = a.train.len();
    if a.dev.len() != n {
        return Err(Error::Input(format!("--dev needs one file per --train file ({n}), got {}", a.dev.len())));
    }
    if !a.sources.is_empty() && a.sources.len() != n {
        return Err(Error::Input(format!("--sources needs one entry per --train file ({n}), got {}", a.sources.len())));
    }
    let w = weights(&a.rule, n)?;
    let mut langs = Vec::with_capacity(n);
    for i in 0..n {
        let sources = match a.sources.get(i).map(String::as_str) {
            None | Some("-") => None,
            Some(p) => Some(SourceCounts::from_file(p)?),
        };
        langs.push(Language {
            name: stem(&a.train[i]),
            train: WordCounts::from_file(&a.train[i])?,
            dev: WordCounts::from_file(&a.dev[i])?,
            weight: w[i],
            sources,
        });
    }
    let mut cfg = config(&a.rule, a.merges);
    cfg.max_new_tokens = a.max_new_tokens;
    cfg.whole_chars = a.whole_chars;
    cfg.log_every = a.log_every;
    let trained = train(&langs, &cfg)?;
    write_outputs(&trained, &a.out, a.trace.as_deref())
}

fn cmd_export(a: ExportArgs) -> Result<()> {
    let text = std::fs::read_to_string(&a.merges).map_err(io_at(&a.merges))?;
    let mut merges = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with("#version") || line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        match (it.next(), it.next(), it.next()) {
            (Some(l), Some(r), None) if !l.is_empty() && !r.is_empty() => merges.push((l.to_string(), r.to_string())),
            _ => {
                return Err(Error::Parse {
                    file: a.merges.display().to_string(),
                    line: i + 1,
                    message: format!("expected `left right`, got {line:?}"),
                })
            }
        }
    }
    let w = write_tokenizer(&a.out, &merges, &a.special_tokens, &a.pipeline.pipeline(), a.vocab_size)?;
    eprintln!("wrote {} (vocabulary {}, {} merges)", a.out.join("tokenizer.json").display(), w.vocab_size, w.merges);
    Ok(())
}
