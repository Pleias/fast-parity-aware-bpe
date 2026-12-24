//! The `pafast` command: from text files to a tokenizer.json that loads and decodes back to its input.

use std::path::{Path, PathBuf};
use std::process::Command;
use tokenizers::Tokenizer;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_pafast"))
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pafast-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const EN: &str = "The cat sat on the mat. The dog sat on the log.\nCats and dogs: 1234567 of them!\n\n\
    Then the cat ran after the dog, and the dog ran after the cat.\n  Indented line\twith a tab.\n";
const FR: &str = "Le chat est sur le tapis. Le chien est sur la bûche.\nLes chats et les chiens : 1 234 567 !\n\n\
    Ensuite le chat a couru après le chien, et le chien après le chat. Déjà vu, ça été.\n";
const RU: &str = "Кошка сидит на коврике. Собака сидит на бревне.\nКошки и собаки: 1234567 штук!\n\n\
    Потом кошка побежала за собакой, а собака за кошкой. Ещё раз, ёжик.\n";
const EL: &str = "Η γάτα κάθεται στο χαλί. Ο σκύλος κάθεται στον κορμό.\n\nΜετά η γάτα έτρεξε πίσω από τον σκύλο.\n";

fn write_corpus(d: &Path) -> (Vec<PathBuf>, Vec<PathBuf>, Vec<String>) {
    let mut train = Vec::new();
    let mut dev = Vec::new();
    let mut texts = Vec::new();
    for (name, t) in [("en", EN), ("fr", FR), ("ru", RU), ("el", EL)] {
        let big = t.repeat(40);
        let p = if name == "ru" {
            // JSON Lines: one document per line
            let p = d.join(format!("{name}.jsonl"));
            let lines: String =
                (0..40).map(|i| serde_json::json!({"text": t, "src": i % 3}).to_string() + "\n").collect();
            std::fs::write(&p, lines).unwrap();
            p
        } else {
            let p = d.join(format!("{name}.txt"));
            std::fs::write(&p, &big).unwrap();
            p
        };
        let q = d.join(format!("{name}.dev.txt"));
        std::fs::write(&q, t).unwrap();
        train.push(p);
        dev.push(q);
        texts.push(t.to_string());
    }
    (train, dev, texts)
}

fn run(cmd: &mut Command) -> std::process::Output {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{:?} failed: {}", cmd, String::from_utf8_lossy(&out.stderr));
    out
}

fn args(v: &[PathBuf]) -> Vec<&std::ffi::OsStr> {
    v.iter().map(|p| p.as_os_str()).collect()
}

#[test]
fn train_writes_a_tokenizer_that_decodes_back() {
    let d = tmp("train");
    let (train, dev, texts) = write_corpus(&d);
    let out = d.join("tok");
    run(bin()
        .arg("train")
        .arg("--train")
        .args(args(&train))
        .arg("--dev")
        .args(args(&dev))
        .args(["--vocab-size", "400", "--special-tokens", "<|endoftext|>", "--quiet", "--global-merges", "20"])
        .arg("--out")
        .arg(&out));
    for f in ["tokenizer.json", "tokenizer_config.json", "merges.txt", "trace.tsv", "train_info.json"] {
        assert!(out.join(f).exists(), "{f} is missing");
    }
    let tok = Tokenizer::from_file(out.join("tokenizer.json")).unwrap();
    assert_eq!(tok.get_vocab_size(true), 400);
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(0));
    for t in &texts {
        let enc = tok.encode(t.as_str(), false).unwrap();
        assert!(enc.get_ids().len() < t.len());
        assert_eq!(tok.decode(enc.get_ids(), false).unwrap(), *t);
    }
    let info: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("train_info.json")).unwrap()).unwrap();
    assert_eq!(info["merges_by_chooser"]["global"], 20);
    assert_eq!(info["vocab_size"], 400);
}

#[test]
fn count_learn_export_gives_the_same_tokenizer_as_train() {
    let d = tmp("steps");
    let (train, dev, _) = write_corpus(&d);
    let a = d.join("a");
    let common = ["--quiet", "--variant", "window", "--window-size", "10"];
    run(bin()
        .arg("train")
        .arg("--train")
        .args(args(&train))
        .arg("--dev")
        .args(args(&dev))
        .args(["--vocab-size", "350", "--save-counts", "--train-weight", "2", "1", "1", "1"])
        .args(common)
        .arg("--out")
        .arg(&a));
    // the same with the three steps, by hand
    let c = d.join("counts");
    run(bin().arg("count").args(args(&train)).arg("--out-dir").arg(&c));
    run(bin().arg("count").args(args(&dev)).arg("--out-dir").arg(c.join("dev")));
    let names = ["en", "fr", "ru", "el"];
    let tr: Vec<PathBuf> = names.iter().map(|n| c.join(format!("{n}.counts.txt"))).collect();
    let dv: Vec<PathBuf> = names.iter().map(|n| c.join("dev").join(format!("{n}.counts.txt"))).collect();
    for (n, p) in names.iter().zip(&tr) {
        let saved = std::fs::read_to_string(a.join("counts").join(format!("{n}.train.counts.txt"))).unwrap();
        assert_eq!(std::fs::read_to_string(p).unwrap(), saved, "counts of {n}");
    }
    let m = d.join("merges.txt");
    run(bin()
        .arg("learn")
        .arg("--train")
        .args(args(&tr))
        .arg("--dev")
        .args(args(&dv))
        .args(["--merges", "1000000", "--max-new-tokens", "94", "--whole-chars", "--log-every", "0"])
        .args(["--variant", "window", "--window-size", "10", "--train-weight", "2", "1", "1", "1"])
        .arg("--out")
        .arg(&m));
    assert_eq!(std::fs::read_to_string(&m).unwrap(), std::fs::read_to_string(a.join("merges.txt")).unwrap());
    let b = d.join("b");
    run(bin().arg("export").arg("--merges").arg(&m).arg("--out").arg(&b).args(["--vocab-size", "350"]));
    assert_eq!(
        std::fs::read_to_string(b.join("tokenizer.json")).unwrap(),
        std::fs::read_to_string(a.join("tokenizer.json")).unwrap()
    );
}

#[test]
fn source_field_and_whole_chars() {
    let d = tmp("sources");
    let (train, dev, texts) = write_corpus(&d);
    let out = d.join("tok");
    run(bin()
        .arg("train")
        .arg("--train")
        .args(args(&train))
        .arg("--dev")
        .args(args(&dev))
        .args(["--vocab-size", "500", "--source-field", "src", "--beta", "0.5", "--quiet", "--save-counts"])
        .arg("--out")
        .arg(&out));
    let s = std::fs::read_to_string(out.join("counts").join("ru.train.sources.txt")).unwrap();
    assert!(s.starts_with("#sources 3\n"), "{}", &s[..40.min(s.len())]);
    let tok = Tokenizer::from_file(out.join("tokenizer.json")).unwrap();
    // whole characters (the default): no token joins a partial character with anything else
    let vocab = tok.get_vocab(false);
    for t in &texts {
        let enc = tok.encode(t.as_str(), false).unwrap();
        assert_eq!(tok.decode(enc.get_ids(), false).unwrap(), *t);
    }
    let dec = byte_decoder();
    // merged tokens only: the 256 byte symbols are single bytes
    for t in vocab.keys().filter(|t| t.chars().count() > 1) {
        let b: Vec<u8> = t.chars().map(|c| dec[&c]).collect();
        let need = match b[0] {
            x if x & 0xE0 == 0xC0 => 2,
            x if x & 0xF0 == 0xE0 => 3,
            x if x & 0xF8 == 0xF0 => 4,
            _ => 0,
        };
        let prefix = b.len() < need && b[1..].iter().all(|&x| x & 0xC0 == 0x80);
        assert!(std::str::from_utf8(&b).is_ok() || prefix, "token {t:?} joins a partial character with other bytes");
    }
}

fn byte_decoder() -> std::collections::HashMap<char, u8> {
    let mut bs: Vec<u32> = (0x21..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(cs.iter()).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

#[test]
fn errors_are_reported() {
    let d = tmp("errors");
    let (train, dev, _) = write_corpus(&d);
    let out = bin()
        .arg("train")
        .arg("--train")
        .args(args(&train))
        .arg("--dev")
        .arg(&dev[0])
        .arg("--out")
        .arg(d.join("x"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--dev needs one file per --train file"));
    let bad = d.join("bad.counts.txt");
    std::fs::write(&bad, "Ġthe 10\nbroken line here\n").unwrap();
    let out = bin()
        .args(["learn", "--merges", "10", "--out"])
        .arg(d.join("m.txt"))
        .arg("--train")
        .arg(&bad)
        .arg("--dev")
        .arg(&bad)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bad.counts.txt:2: expected `word count`"), "{err}");
    let out = bin().args(["learn", "--merges", "x"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2), "a usage error exits with 2");
    let missing = bin().args(["train", "--train", "nope.txt", "--bpe", "--out"]).arg(d.join("y")).output().unwrap();
    assert!(String::from_utf8_lossy(&missing.stderr).contains("nope.txt"));
}
