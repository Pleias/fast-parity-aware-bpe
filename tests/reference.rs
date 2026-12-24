//! The trainer against a naive reference implementation: pair counts recounted from scratch at every step, merges
//! applied word by word. Covers what the Python checks cannot: whole characters, training weights, source-aware
//! scores, the parallel code paths and the thread count.

use fast_parity_aware_bpe::{train, Chooser, Config, Error, Language, SourceCounts, Stop, Variant, WordCounts};
use std::collections::{BTreeMap, HashMap};

/// splitmix64
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn range(&mut self, a: usize, b: usize) -> usize {
        a + self.below(b - a + 1)
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
}

fn byte_chars() -> Vec<char> {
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
    let mut out = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

fn enc(s: &str, bc: &[char]) -> String {
    s.bytes().map(|b| bc[b as usize]).collect()
}

const EXTRA: [&str; 6] = ["éü", "жд", "λμ", "中文", "😀", "अन"];

fn words(rng: &mut Rng, alpha: &[char], n: usize, bc: &[char]) -> BTreeMap<String, i64> {
    let mut d = BTreeMap::new();
    for _ in 0..n {
        let mut w: String = (0..rng.range(1, 8)).map(|_| rng.pick(alpha)).collect();
        if rng.below(3) == 0 {
            w.insert(0, ' ');
        }
        *d.entry(enc(&w, bc)).or_insert(0) += rng.range(1, 40) as i64;
    }
    d
}

fn text(d: &BTreeMap<String, i64>) -> String {
    d.iter().map(|(w, c)| format!("{w} {c}\n")).collect()
}

/// The number of sources, and each word's (source, count) list.
type Sources = (usize, BTreeMap<String, Vec<(u32, u32)>>);
/// A training word: its symbols, its weighted count per language, its (language, source, count) list.
type RefWord = (Vec<String>, Vec<i64>, Vec<(usize, u32, u32)>);

/// One language of the reference: counts, dev counts, weight, and per word its (source, count) list.
struct RefLang {
    train: BTreeMap<String, i64>,
    dev: BTreeMap<String, i64>,
    weight: i64,
    sources: Option<Sources>,
}

const FIX: u32 = 20;
fn fix(n: u64, beta: f64) -> i64 {
    if n == 0 {
        0
    } else {
        ((n as f64).powf(beta) * (1u64 << FIX) as f64).round() as i64
    }
}

fn chars(w: &str) -> Vec<String> {
    w.chars().map(|c| c.to_string()).collect()
}

fn apply(seg: &[String], l: &str, r: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(seg.len());
    let mut i = 0;
    while i < seg.len() {
        if i + 1 < seg.len() && seg[i] == l && seg[i + 1] == r {
            out.push(format!("{l}{r}"));
            i += 2;
        } else {
            out.push(seg[i].clone());
            i += 1;
        }
    }
    out
}

/// The same rule as the whole-characters rule of the trainer, written from its definition.
fn whole_chars_ok(s: &str, bc: &[char]) -> bool {
    let mut bytes = Vec::new();
    for c in s.chars() {
        match bc.iter().position(|&x| x == c) {
            Some(b) => bytes.push(b as u8),
            None => return true,
        }
    }
    if std::str::from_utf8(&bytes).is_ok() {
        return true;
    }
    let need = match bytes[0] {
        b if b & 0xE0 == 0xC0 => 2,
        b if b & 0xF0 == 0xE0 => 3,
        b if b & 0xF8 == 0xF0 => 4,
        _ => return false,
    };
    bytes.len() < need && bytes[1..].iter().all(|&b| b & 0xC0 == 0x80)
}

fn reference(langs: &[RefLang], cfg: &Config, bc: &[char]) -> Vec<(String, String, Chooser, i64)> {
    let nl = langs.len();
    let any_src = langs.iter().any(|l| l.sources.is_some());
    // distinct training words: segmentation, weighted count per language, sources (global ids)
    let mut base = vec![0u32; nl];
    let mut nsrc = 0u32;
    for (i, l) in langs.iter().enumerate() {
        base[i] = nsrc;
        nsrc += l.sources.as_ref().map_or(0, |s| s.0 as u32);
    }
    let mut tw: BTreeMap<String, RefWord> = BTreeMap::new();
    for (i, l) in langs.iter().enumerate() {
        for (w, &c) in &l.train {
            let e = tw.entry(w.clone()).or_insert_with(|| (chars(w), vec![0; nl], vec![]));
            e.1[i] += c * l.weight;
            if let Some((_, s)) = &l.sources {
                for &(a, n) in &s[w] {
                    e.2.push((i, base[i] + a, n));
                }
            }
        }
    }
    let mut dev: Vec<Vec<(Vec<String>, i64)>> =
        langs.iter().map(|l| l.dev.iter().map(|(w, &c)| (chars(w), c)).collect()).collect();
    let mut hist: std::collections::VecDeque<usize> = Default::default();
    let mut out = Vec::new();
    while out.len() < cfg.merges {
        let it = out.len();
        let lengths: Vec<i64> = dev.iter().map(|d| d.iter().map(|(s, c)| s.len() as i64 * c).sum()).collect();
        let col = if it < cfg.global_merges {
            nl
        } else if let Variant::Window { window, alpha } = cfg.variant {
            let thr = alpha / (if cfg.global_merges > 0 { nl + 1 } else { nl }) as f64;
            let mut mask = vec![true; nl];
            let c = loop {
                let mut b: Option<usize> = None;
                for i in 0..nl {
                    if mask[i] && b.is_none_or(|b| lengths[i] > lengths[b]) {
                        b = Some(i);
                    }
                }
                let b = b.unwrap();
                if hist.iter().filter(|&&x| x == b).count() as f64 / window as f64 <= thr {
                    break b;
                }
                mask[b] = false;
            };
            if hist.len() == window {
                hist.pop_front();
            }
            hist.push_back(c);
            c
        } else {
            (0..nl).fold(0, |b, i| if lengths[i] > lengths[b] { i } else { b })
        };
        let sa = |l: usize| any_src && (l == nl || langs[l].sources.is_some());
        // raw counts per language and counts per source, from scratch
        let mut raw: HashMap<(String, String), Vec<i64>> = HashMap::new();
        let mut per_src: HashMap<(String, String), HashMap<u32, u64>> = HashMap::new();
        for (seg, cnt, src) in tw.values() {
            for k in 0..seg.len().saturating_sub(1) {
                let p = (seg[k].clone(), seg[k + 1].clone());
                let e = raw.entry(p.clone()).or_insert_with(|| vec![0; nl]);
                for l in 0..nl {
                    e[l] += cnt[l];
                }
                for &(_, s, n) in src {
                    *per_src.entry(p.clone()).or_default().entry(s).or_insert(0) += n as u64;
                }
            }
        }
        let score = |p: &(String, String)| -> i64 {
            let r = &raw[p];
            let src_score = |l: usize| -> i64 {
                let m = per_src.get(p);
                let v: i64 = m.map_or(0, |m| {
                    m.iter()
                        .filter(|(&s, _)| s >= base[l] && s < base[l] + langs[l].sources.as_ref().unwrap().0 as u32)
                        .map(|(_, &n)| fix(n, cfg.beta))
                        .sum()
                });
                v * langs[l].weight
            };
            if col < nl {
                if sa(col) {
                    if r[col] > 0 {
                        src_score(col)
                    } else {
                        0
                    }
                } else {
                    r[col]
                }
            } else if any_src {
                (0..nl)
                    .map(|l| {
                        if sa(l) {
                            if r[l] > 0 {
                                src_score(l)
                            } else {
                                0
                            }
                        } else {
                            r[l] << FIX
                        }
                    })
                    .sum()
            } else {
                r.iter().sum()
            }
        };
        let fx = if sa(col) { FIX } else { 0 };
        let mut best: Option<((String, String), i64)> = None;
        for p in raw.keys() {
            let s = score(p);
            if s <= 0 || (cfg.whole_chars && !whole_chars_ok(&format!("{}{}", p.0, p.1), bc)) {
                continue;
            }
            let better = match &best {
                None => true,
                Some((q, t)) => (s, p.0.as_bytes(), p.1.as_bytes()) > (*t, q.0.as_bytes(), q.1.as_bytes()),
            };
            if better {
                best = Some((p.clone(), s));
            }
        }
        let Some((p, s)) = best else { break };
        if s < cfg.min_frequency << fx {
            break;
        }
        for e in tw.values_mut() {
            e.0 = apply(&e.0, &p.0, &p.1);
        }
        for d in &mut dev {
            for e in d.iter_mut() {
                e.0 = apply(&e.0, &p.0, &p.1);
            }
        }
        out.push((p.0, p.1, if col == nl { Chooser::Global } else { Chooser::Language(col) }, s >> fx));
    }
    out
}

fn sources_for(rng: &mut Rng, d: &BTreeMap<String, i64>) -> Sources {
    let ns = rng.range(2, 9);
    let mut m = BTreeMap::new();
    for (w, &c) in d {
        let mut parts: BTreeMap<u32, u32> = BTreeMap::new();
        let mut left = c as usize;
        while left > 0 {
            let k = rng.range(1, left);
            *parts.entry(rng.below(ns) as u32).or_insert(0) += k as u32;
            left -= k;
        }
        m.insert(w.clone(), parts.into_iter().collect());
    }
    (ns, m)
}

fn source_text(ns: usize, m: &BTreeMap<String, Vec<(u32, u32)>>) -> String {
    let mut t = format!("#sources {ns}\n");
    for (w, v) in m {
        t.push_str(w);
        for (s, n) in v {
            t.push_str(&format!(" {s}:{n}"));
        }
        t.push('\n');
    }
    t
}

#[test]
fn same_merges_as_the_reference() {
    let bc = byte_chars();
    let mut failures = Vec::new();
    for seed in 0..60u64 {
        let mut rng = Rng(seed);
        let nl = rng.range(1, 4);
        let mut refs = Vec::new();
        let mut langs = Vec::new();
        let with_src = rng.below(3) == 0;
        for l in 0..nl {
            let mut alpha: Vec<char> = "abcde".chars().collect();
            alpha.extend(EXTRA[rng.below(EXTRA.len())].chars());
            alpha.extend((0..rng.range(0, 2)).map(|k| char::from_u32(0x400 + 40 * l as u32 + k as u32).unwrap()));
            let n = rng.pick(&[80, 300]);
            let t = words(&mut rng, &alpha, n, &bc);
            let d = words(&mut rng, &alpha, 40, &bc);
            let weight = if rng.below(3) == 0 { rng.range(2, 3) as i64 } else { 1 };
            let sources = if with_src && rng.below(2) == 0 { Some(sources_for(&mut rng, &t)) } else { None };
            let mut lang = Language::new(
                format!("l{l}"),
                WordCounts::from_text("t", text(&t)),
                WordCounts::from_text("d", text(&d)),
            );
            lang.weight = weight as u32;
            lang.sources = sources.as_ref().map(|(ns, m)| SourceCounts::from_text("s", source_text(*ns, m)));
            langs.push(lang);
            refs.push(RefLang { train: t, dev: d, weight, sources });
        }
        let cfg = Config {
            merges: rng.pick(&[30, 120]),
            global_merges: rng.pick(&[0, 0, 4, 1000]),
            variant: if rng.below(2) == 0 { Variant::Base } else { Variant::Window { window: 10, alpha: 2.0 } },
            min_frequency: rng.pick(&[1, 2, 4]),
            whole_chars: rng.below(2) == 0,
            beta: rng.pick(&[0.5, 0.75, 1.0]),
            threads: rng.pick(&[1, 3]),
            parallel_threshold: rng.pick(&[1, 5, 20_000]),
            ..Config::default()
        };
        let got: Vec<_> =
            train(&langs, &cfg).unwrap().merges.into_iter().map(|m| (m.left, m.right, m.chooser, m.score)).collect();
        let want = reference(&refs, &cfg, &bc);
        if got != want {
            let k = (0..got.len().min(want.len())).find(|&i| got[i] != want[i]);
            failures.push(format!(
                "seed {seed} ({cfg:?}): first difference at {k:?} of {} / {}",
                got.len(),
                want.len()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn lang(name: &str, train: &str, dev: &str) -> Language {
    Language::new(name, WordCounts::from_text(name, train), WordCounts::from_text(name, dev))
}

#[test]
fn one_language_is_plain_bpe() {
    let l = vec![lang("a", "hug 10\npug 5\npun 12\nbun 4\nhugs 5\n", "hug 1\n")];
    let parity = train(&l, &Config { merges: 10, ..Config::default() }).unwrap();
    let bpe = train(&l, &Config { merges: 10, global_merges: 10, ..Config::default() }).unwrap();
    assert_eq!(parity.pairs(), bpe.pairs());
    let first: Vec<_> = parity.pairs().into_iter().take(2).collect();
    assert_eq!(first, [("u".to_string(), "g".to_string()), ("u".to_string(), "n".to_string())]);
}

#[test]
fn a_weight_is_the_same_as_repeated_counts() {
    let a = "aab 3\nabb 2\nbba 7\n";
    let a2 = "aab 6\nabb 4\nbba 14\n";
    let b = "ccd 4\ncdd 9\nab 2\n";
    let dev = "aab 1\nccd 1\n";
    let mut w = vec![lang("a", a, dev), lang("b", b, dev)];
    w[0].weight = 2;
    let cfg = Config { merges: 6, min_frequency: 1, ..Config::default() };
    let x = train(&w, &cfg).unwrap();
    let y = train(&[lang("a", a2, dev), lang("b", b, dev)], &cfg).unwrap();
    assert_eq!(x.merges, y.merges);
}

#[test]
fn stops_at_max_new_tokens() {
    // "a bc" and "ab c" both make "abc": the second does not count as a new token
    let l = vec![lang("a", "abc 100\nxyz 50\n", "abc 1\n")];
    let t = train(&l, &Config { merges: 100, max_new_tokens: Some(3), min_frequency: 1, ..Config::default() }).unwrap();
    assert_eq!(t.new_tokens, 3);
    assert_eq!(t.stop, Stop::NewTokens);
    let t = train(&l, &Config { merges: 100, min_frequency: 1, ..Config::default() }).unwrap();
    assert_eq!(t.stop, Stop::MinFrequency(Chooser::Language(0)));
    assert_eq!(t.merges.len(), 4);
}

#[test]
fn clear_errors_for_bad_input() {
    let e = train(&[lang("a", "ab 1\nabc\n", "")], &Config::default()).unwrap_err();
    assert!(matches!(&e, Error::Parse { line: 2, .. }), "{e}");
    let e = train(&[lang("a", "ab x\n", "")], &Config::default()).unwrap_err();
    assert!(e.to_string().contains("bad count"), "{e}");
    let mut l = lang("a", "ab 3\n", "");
    l.sources = Some(SourceCounts::from_text("s", "#sources 2\nab 0:1 1:1\n"));
    let e = train(&[l], &Config::default()).unwrap_err();
    assert!(e.to_string().contains("over its sources"), "{e}");
    let mut l = lang("a", "ab 3\n", "");
    l.sources = Some(SourceCounts::from_text("s", "#sources 2\nab 0:1 5:2\n"));
    assert!(train(&[l], &Config::default()).unwrap_err().to_string().contains("out of range"));
    let mut l = lang("a", "ab 3\n", "");
    l.sources = Some(SourceCounts::from_text("s", "ab 0:3\n"));
    assert!(matches!(train(&[l], &Config::default()).unwrap_err(), Error::Parse { line: 1, .. }));
    let mut l = lang("a", "ab 3\n", "");
    l.weight = 0;
    assert!(train(&[l], &Config::default()).is_err());
    assert!(WordCounts::from_counts("x", [("a b", 1)]).is_err());
}
