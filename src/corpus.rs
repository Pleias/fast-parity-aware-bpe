//! The corpus: every distinct word of all languages once, in one flat array of slots.
//!
//! A word of n symbols takes n slots, followed by a separator. Slots never move. A live token keeps its id in its
//! first and last slot, and its length (in slots) in `ln` at both ends (`HI` marks the last slot of a token that
//! is longer than one slot); merging two tokens rewrites the two outer slots and marks the two inner ones `DEAD`.
//! Each word has a record in `wd`: its total count and its count in each language (sparse).

use crate::error::{Error, Result};
use crate::hash::{Fx, FxMap, K};
use compact_str::CompactString as CS;
use rayon::prelude::*;
use std::hash::Hasher;

pub(crate) const SEP: u32 = u32::MAX;
pub(crate) const DEAD: u32 = u32::MAX - 1;
/// In `ln`: marks a token's last slot (when it is not also its first).
pub(crate) const HI: u32 = 1 << 31;
/// Marks a negative count change in a (pair, word) event, so word record offsets must stay below it.
pub(crate) const NEG: u32 = 1 << 31;
/// The most languages: a language id has 8 bits in a word record.
pub const MAX_LANGUAGES: usize = 255;
/// Shards of the words while the corpus is built.
const NW: usize = 64;

/// The symbols (initial characters and merged tokens) and their ids.
pub(crate) struct Syms {
    pub(crate) s: Vec<CS>,
    pub(crate) id: FxMap<CS, u32>,
}

impl Syms {
    pub(crate) fn new() -> Self {
        Syms { s: Vec::new(), id: FxMap::default() }
    }
    /// The id of `x`, new if `x` is new.
    pub(crate) fn get(&mut self, x: &str) -> u32 {
        if let Some(&i) = self.id.get(x) {
            return i;
        }
        let i = self.s.len() as u32;
        self.s.push(CS::from(x));
        self.id.insert(CS::from(x), i);
        i
    }
}

/// Flat corpus of distinct words (over all languages), each with sparse per-language counts.
/// `wo`: per slot, the offset of its word's record in `wd`. `cuts`: chunk bounds at separators, for parallel merges.
pub(crate) struct Corpus {
    pub(crate) tok: Vec<u32>,
    pub(crate) ln: Vec<u32>,
    pub(crate) wo: Vec<u32>,
    pub(crate) wd: Vec<u64>,
    pub(crate) words: usize,
    pub(crate) cuts: Vec<usize>,
}

/// A word's record in `wd`: (total count, [language << 48 | count]).
#[inline]
pub(crate) fn rec(wd: &[u64], o: usize) -> (i64, &[u64]) {
    let h = wd[o];
    ((h & ((1 << 56) - 1)) as i64, &wd[o + 1..o + 1 + (h >> 56) as usize])
}

/// (language, count) of an entry of a word record.
#[inline]
pub(crate) fn lang(x: u64) -> (usize, i64) {
    ((x >> 48) as usize, (x & ((1 << 48) - 1)) as i64)
}

/// The built corpus, the symbol count of each language over all its words, and with sources the column of each
/// source and the (source, count) lists of the words (a word's record ends with its range in `sv`).
pub(crate) struct Built {
    pub(crate) corpus: Corpus,
    pub(crate) lengths: Vec<i64>,
    pub(crate) src_col: Vec<u16>,
    pub(crate) sv: Vec<(u32, u32)>,
}

/// One input text: (name for errors, text).
pub(crate) type Named<'a> = (&'a str, &'a str);

type Word = (Vec<u32>, Vec<(u16, i64)>, i64, Vec<(u32, u32)>);
/// A distinct word of a shard: the word, its count per language, its total count.
type ShardWord<'a> = (&'a str, Vec<(u16, i64)>, i64);
/// A shard: its words, its symbols, the (source, count) list of each word.
type ShardWords<'a> = (Vec<ShardWord<'a>>, Vec<&'a str>, Vec<Vec<(u32, u32)>>);

fn parse_error(file: &str, text: &str, at: usize, j: usize, message: String) -> Error {
    Error::Parse { file: file.to_string(), line: text[..at].matches('\n').count() + j + 1, message }
}

/// Pieces of the texts cut at line ends, in text order: (text index, start, end).
fn cut(texts: &[&str]) -> Vec<(u16, usize, usize)> {
    let mut pieces = Vec::new();
    for (l, t) in texts.iter().enumerate() {
        let n = (t.len() >> 22).max(1);
        let mut a = 0;
        for k in 1..=n {
            let mut b = if k == n { t.len() } else { (t.len() * k / n).max(a) };
            while b < t.len() && t.as_bytes()[b - 1] != b'\n' {
                b += 1;
            }
            if b > a {
                pieces.push((l as u16, a, b));
            }
            a = b;
        }
    }
    pieces
}

/// Build the corpus of the words with at least 2 symbols. `weights` multiply the counts of each text.
/// `sources`: empty, or one entry per text (None: raw counts for that text).
pub(crate) fn build(texts: &[Named], sources: &[Option<Named>], weights: &[i64], syms: &mut Syms) -> Result<Built> {
    let nl = texts.len();
    if nl > MAX_LANGUAGES {
        return Err(Error::input(format!("at most {MAX_LANGUAGES} languages, not {nl}")));
    }
    let with_src = sources.iter().any(|s| s.is_some());
    let (mut src_col, mut src_base): (Vec<u16>, Vec<u32>) = (vec![], vec![]);
    let mut sbody: Vec<&str> = vec![];
    let mut snames: Vec<&str> = vec![];
    if with_src {
        for (l, s) in sources.iter().enumerate() {
            src_base.push(src_col.len() as u32);
            let Some((name, t)) = *s else {
                sbody.push("");
                snames.push("");
                continue;
            };
            let bad = || Error::Parse { file: name.to_string(), line: 1, message: "expected `#sources N`".into() };
            let (h, b) = t.split_once('\n').ok_or_else(bad)?;
            let n: usize = h.strip_prefix("#sources ").and_then(|x| x.trim().parse().ok()).ok_or_else(bad)?;
            src_col.resize(src_col.len() + n, l as u16);
            sbody.push(b);
            snames.push(name);
        }
    }
    let refs: Vec<&str> = texts.iter().map(|x| x.1).collect();
    let pieces: Vec<(u16, usize, &str)> =
        cut(&refs).into_iter().map(|(l, a, b)| (l, a, &refs[l as usize][a..b])).collect();
    let spieces: Vec<(u16, usize, &str)> =
        cut(&sbody).into_iter().map(|(l, a, b)| (l, a, &sbody[l as usize][a..b])).collect();
    let shard_of = |w: &str| {
        let mut h = Fx::default();
        h.write(w.as_bytes());
        (h.finish().wrapping_mul(K) >> 58) as usize
    };
    // each piece of a source file: (word, its source entries) spread over shards by hash
    let sparsed: Vec<Vec<Vec<(&str, &str)>>> = spieces
        .par_iter()
        .map(|&(_, _, t)| {
            let mut v: Vec<Vec<(&str, &str)>> = vec![Vec::new(); NW];
            for line in t.split('\n') {
                if let Some((w, x)) = line.split_once(' ') {
                    v[shard_of(w)].push((w, x));
                }
            }
            v
        })
        .collect();
    // each piece: words spread over shards by hash
    let parsed: Vec<Vec<Vec<(&str, i64)>>> = pieces
        .par_iter()
        .map(|&(l, at, t)| {
            let (file, full) = texts[l as usize];
            let weight = weights.get(l as usize).copied().unwrap_or(1);
            let mut v: Vec<Vec<(&str, i64)>> = vec![Vec::new(); NW];
            for (j, line) in t.split('\n').enumerate() {
                if line.is_empty() {
                    continue;
                }
                let x = line.trim_matches(|c| c == '\r' || c == '\n' || c == ' ');
                let mut parts = x.split(' ');
                let (Some(w), Some(c), None) = (parts.next(), parts.next(), parts.next()) else {
                    return Err(parse_error(file, full, at, j, format!("expected `word count`, got {line:?}")));
                };
                let c: i64 = match c.parse() {
                    Ok(c) if c >= 0 => c,
                    _ => return Err(parse_error(file, full, at, j, format!("bad count {c:?}"))),
                };
                let c = c
                    .checked_mul(weight)
                    .ok_or_else(|| parse_error(file, full, at, j, "the count times the weight is too large".into()))?;
                v[shard_of(w)].push((w, c));
            }
            Ok(v)
        })
        .collect::<Result<_>>()?;
    // each shard: distinct words with counts per language (languages ascending), and its symbols
    let shards: Vec<ShardWords> = (0..NW)
        .into_par_iter()
        .map(|s| -> Result<ShardWords> {
            let mut idx: FxMap<&str, u32> = FxMap::default();
            let mut ws: Vec<ShardWord> = Vec::new();
            for (pi, v) in parsed.iter().enumerate() {
                let l = pieces[pi].0;
                for &(w, n) in &v[s] {
                    let i = *idx.entry(w).or_insert_with(|| {
                        ws.push((w, vec![], 0));
                        ws.len() as u32 - 1
                    }) as usize;
                    let e = &mut ws[i];
                    match e.1.last_mut() {
                        Some(x) if x.0 == l => x.1 += n,
                        _ => e.1.push((l, n)),
                    }
                    e.2 = e.2.checked_add(n).ok_or_else(|| Error::input(format!("the count of {w:?} is too large")))?;
                }
            }
            let mut sl: Vec<Vec<(u32, u32)>> = vec![Vec::new(); if with_src { ws.len() } else { 0 }];
            let mut sums: FxMap<(u32, u16), i64> = FxMap::default();
            for (pi, v) in sparsed.iter().enumerate() {
                let l = spieces[pi].0;
                let name = snames[l as usize];
                let n_src = src_col.partition_point(|&c| c <= l) as u32 - src_base[l as usize];
                for &(w, x) in &v[s] {
                    let Some(&i) = idx.get(w) else {
                        return Err(Error::input(format!(
                            "{name}: the word {w:?} is in the source counts but not in the word counts of its language"
                        )));
                    };
                    for y in x.split(' ') {
                        let entry =
                            y.split_once(':').and_then(|(a, n)| Some((a.parse::<u32>().ok()?, n.parse().ok()?)));
                        let Some((a, n)) = entry else {
                            return Err(Error::input(format!(
                                "{name}: bad source entry {y:?} of {w:?} (expected s:n)"
                            )));
                        };
                        if a >= n_src {
                            return Err(Error::input(format!(
                                "{name}: source {a} of {w:?} is out of range (the header says {n_src} sources)"
                            )));
                        }
                        sl[i as usize].push((src_base[l as usize] + a, n));
                        *sums.entry((i, l)).or_insert(0) += n as i64;
                    }
                }
            }
            if with_src {
                for (i, (w, ls, _)) in ws.iter().enumerate() {
                    for &(l, n) in ls {
                        if sources[l as usize].is_some() {
                            let x = sums.get(&(i as u32, l)).copied().unwrap_or(0)
                                * weights.get(l as usize).copied().unwrap_or(1);
                            if x != n {
                                return Err(Error::input(format!(
                                    "{}: the count of {w:?} is {n} (with its weight), but {x} over its sources",
                                    texts[l as usize].0
                                )));
                            }
                        }
                    }
                }
            }
            let mut seen: FxMap<&str, ()> = FxMap::default();
            for (w, _, _) in &ws {
                for (i, ch) in w.char_indices() {
                    seen.insert(&w[i..i + ch.len_utf8()], ());
                }
            }
            Ok((ws, seen.into_keys().collect(), sl))
        })
        .collect::<Result<_>>()?;
    drop(parsed);
    drop(sparsed);
    let mut all: Vec<&str> = shards.iter().flat_map(|x| x.1.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    for x in all {
        syms.get(x);
    }
    let sid = &syms.id;
    // one character -> id, without hashing
    let mut ctab: Vec<u32> = Vec::new();
    for (x, &i) in sid.iter() {
        let mut ch = x.chars();
        if let (Some(c), None) = (ch.next(), ch.next()) {
            let c = c as usize;
            if ctab.len() <= c {
                ctab.resize(c + 1, u32::MAX);
            }
            ctab[c] = i;
        }
    }
    let ctab = &ctab;
    let res: Vec<(Vec<Word>, Vec<i64>)> = shards
        .into_par_iter()
        .map(|(ws, _, mut sl)| {
            let mut len = vec![0i64; nl];
            let mut out = Vec::new();
            for (i, (w, ls, t)) in ws.into_iter().enumerate() {
                let v: Vec<u32> = w.chars().map(|c| ctab[c as usize]).collect();
                for &(l, n) in &ls {
                    len[l as usize] += v.len() as i64 * n;
                }
                if v.len() >= 2 {
                    out.push((v, ls, t, if with_src { std::mem::take(&mut sl[i]) } else { vec![] }));
                }
            }
            (out, len)
        })
        .collect();
    let mut lengths = vec![0i64; nl];
    let mut words: Vec<Word> = Vec::new();
    for (w, l) in res {
        for i in 0..nl {
            lengths[i] += l[i];
        }
        words.extend(w);
    }
    if words.par_iter().any(|w| w.2 >= 1 << 56 || w.1.iter().any(|x| x.1 >= 1 << 48)) {
        return Err(Error::input("a word count is too large (the limit is 2^48 per language)"));
    }
    words.par_sort_by_key(|w| std::cmp::Reverse(w.2));
    // layout, in parallel by groups of words, each writing its own part
    let g = (words.len() / 256).max(1);
    let xr = if with_src { 2 } else { 0 }; // the range in `sv` at the end of a record
    let sizes: Vec<(usize, usize, usize)> = words
        .par_chunks(g)
        .map(|ws| ws.iter().fold((0, 0, 0), |a, w| (a.0 + w.0.len() + 1, a.1 + 1 + w.1.len() + xr, a.2 + w.3.len())))
        .collect();
    let mut sv: Vec<(u32, u32)> = vec![(0, 0); sizes.iter().map(|x| x.2).sum()];
    let slots = 1 + sizes.iter().map(|x| x.0).sum::<usize>();
    let nwd = sizes.iter().map(|x| x.1).sum::<usize>();
    if slots >= u32::MAX as usize || nwd >= NEG as usize {
        return Err(Error::input(format!(
            "the corpus is too large: {slots} symbols in its distinct words (the limit is 2^32), {nwd} record entries \
             (the limit is 2^31); use fewer distinct words (a higher minimum count when counting)"
        )));
    }
    let mut c = Corpus {
        tok: vec![0; slots],
        ln: vec![0; slots],
        wo: vec![0; slots],
        wd: vec![0; nwd],
        words: words.len(),
        cuts: vec![],
    };
    c.tok[0] = SEP;
    c.wo[0] = u32::MAX;
    {
        type Job<'a> = (
            &'a [Word],
            &'a mut [u32],
            &'a mut [u32],
            &'a mut [u32],
            &'a mut [u64],
            usize,
            &'a mut [(u32, u32)],
            usize,
        );
        let mut jobs: Vec<Job> = Vec::new();
        let (mut t, mut l, mut o, mut d, mut e) =
            (&mut c.tok[1..], &mut c.ln[1..], &mut c.wo[1..], &mut c.wd[..], &mut sv[..]);
        let (mut base, mut sbase) = (0usize, 0usize);
        for (k, ws) in words.chunks(g).enumerate() {
            let (n, m, z) = sizes[k];
            let (t1, t2) = std::mem::take(&mut t).split_at_mut(n);
            let (l1, l2) = std::mem::take(&mut l).split_at_mut(n);
            let (o1, o2) = std::mem::take(&mut o).split_at_mut(n);
            let (d1, d2) = std::mem::take(&mut d).split_at_mut(m);
            let (e1, e2) = std::mem::take(&mut e).split_at_mut(z);
            jobs.push((ws, t1, l1, o1, d1, base, e1, sbase));
            t = t2;
            l = l2;
            o = o2;
            d = d2;
            e = e2;
            base += m;
            sbase += z;
        }
        jobs.into_par_iter().for_each(|(ws, tok, ln, wo, wd, base, se, sbase)| {
            let (mut p, mut q, mut z) = (0, 0, 0);
            for (s, ls, t, sl) in ws {
                let off = (base + q) as u32;
                for &x in s {
                    tok[p] = x;
                    ln[p] = 1;
                    wo[p] = off;
                    p += 1;
                }
                tok[p] = SEP;
                ln[p] = 0;
                wo[p] = u32::MAX;
                p += 1;
                wd[q] = ((ls.len() as u64) << 56) | *t as u64;
                q += 1;
                for &(l, n) in ls {
                    wd[q] = ((l as u64) << 48) | n as u64;
                    q += 1;
                }
                if xr > 0 {
                    se[z..z + sl.len()].copy_from_slice(sl);
                    wd[q] = (sbase + z) as u64;
                    z += sl.len();
                    wd[q + 1] = (sbase + z) as u64;
                    q += 2;
                }
            }
        });
    }
    drop(words);
    // chunks cut at separators, a few per thread
    let parts = rayon::current_num_threads() * 4;
    let n = c.tok.len();
    c.cuts.push(0);
    for k in 1..parts {
        let mut x = (n * k / parts).max(c.cuts[c.cuts.len() - 1] + 1);
        while x < n && c.tok[x] != SEP {
            x += 1;
        }
        if x < n {
            c.cuts.push(x);
        }
    }
    c.cuts.push(n);
    Ok(Built { corpus: c, lengths, src_col, sv })
}
