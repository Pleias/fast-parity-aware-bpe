//! The merge loop of parity-aware BPE.
//!
//! Pair counts are kept per column (each language, and the global sum over all languages) in sparse maps, and pairs
//! are spread over 64 shards by hash: a merge's count changes go straight to their shard as (pair, word, sign)
//! events, and each shard turns them into column counts, in parallel for large merges. Each column of each shard has
//! a max-queue of (count, pair) entries that are upper bounds, repaired when they come to the top. Each pair keeps
//! the slots where it was born; an occurrence is checked against the corpus when it is used, so a merge visits only
//! the places where its pair occurs, and only the pairs next to a merge change.
//!
//! Source-aware counts: in a column with sources, the score of a pair is the sum over the sources of
//! (count in the source)^beta. The raw counts bound the score from above (n^beta <= n), so the queue of such a column
//! holds bounds, and the exact score is counted from the occurrences only for a pair that comes to the top.

use crate::bytes::{byte_decoder, whole_chars_ok};
use crate::corpus::{build, lang, rec, Corpus, Named, Syms, DEAD, HI, NEG, SEP};
use crate::error::{Error, Result};
use crate::hash::{FxMap, K};
use crate::input::Language;
use compact_str::CompactString as CS;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};
use std::io::Write;
use std::time::Instant;

/// How the parity-aware steps choose the language whose best pair is merged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Variant {
    /// The language whose dev text has the most tokens (the rule of the paper).
    Base,
    /// The moving-window variant of the paper: as `Base`, but a language that chose more than a share
    /// `alpha / languages` of the last `window` parity-aware merges is skipped. (With global merges, the share is
    /// `alpha / (languages + 1)`, as in the original code.)
    Window { window: usize, alpha: f64 },
}

/// Training options. `Config::default()` gives the settings of the paper (base variant, no global merges).
#[derive(Clone, Debug)]
pub struct Config {
    /// The most merges to learn.
    pub merges: usize,
    /// Stop when this many distinct new tokens exist (two merges can make the same token, for example `a bc` and
    /// `ab c`). None: no limit besides `merges`.
    pub max_new_tokens: Option<usize>,
    /// The first `global_merges` merges are plain BPE merges on the counts of all languages together; the parity
    /// rule chooses the language of the later merges. `global_merges >= merges` gives plain BPE.
    pub global_merges: usize,
    /// The parity rule.
    pub variant: Variant,
    /// Stop when the best pair of the chosen column has a count (or a source-aware score) below this.
    pub min_frequency: i64,
    /// Merge only into whole UTF-8 characters, or into a proper prefix of one character (byte-level symbols).
    /// A partial character can then only grow into its own character and never joins other text.
    pub whole_chars: bool,
    /// The power of source-aware scores (0 < beta <= 1). Only used for languages with sources.
    pub beta: f64,
    /// Threads (0: all cores).
    pub threads: usize,
    /// Print progress to stderr every this many merges (0: quiet).
    pub log_every: usize,
    /// A merge with at least this many occurrences is made in parallel. It changes the speed, not the merges.
    pub parallel_threshold: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            merges: 32_000,
            max_new_tokens: None,
            global_merges: 0,
            variant: Variant::Base,
            min_frequency: 2,
            whole_chars: false,
            beta: 0.75,
            threads: 0,
            log_every: 0,
            parallel_threshold: 20_000,
        }
    }
}

/// Who chose a merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chooser {
    /// A global merge (counts of all languages together).
    Global,
    /// The language with this index.
    Language(usize),
}

/// One learned merge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Merge {
    pub left: String,
    pub right: String,
    /// The column whose best pair this was.
    pub chooser: Chooser,
    /// The count of the pair in that column (with sources: the source-aware score, rounded down).
    pub score: i64,
}

/// Why training stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// `Config::merges` merges were learned.
    Merges,
    /// `Config::max_new_tokens` tokens exist.
    NewTokens,
    /// The best pair of the chosen column was below `Config::min_frequency`.
    MinFrequency(Chooser),
}

/// The result of training.
#[derive(Clone, Debug)]
pub struct Trained {
    /// The merges, in order.
    pub merges: Vec<Merge>,
    /// The number of distinct tokens the merges made.
    pub new_tokens: usize,
    /// The number of languages.
    pub languages: usize,
    pub stop: Stop,
    /// Seconds from the start to the end of training.
    pub seconds: f64,
}

impl Trained {
    /// Write the merges in the `merges.txt` format of Hugging Face (`#version: 0.2`, then `left right` lines).
    pub fn write_merges(&self, w: &mut impl Write) -> std::io::Result<()> {
        writeln!(w, "#version: 0.2")?;
        for m in &self.merges {
            writeln!(w, "{} {}", m.left, m.right)?;
        }
        Ok(())
    }

    /// Write one `step<TAB>column<TAB>score` line per merge; the column of a global merge is the number of
    /// languages.
    pub fn write_trace(&self, w: &mut impl Write) -> std::io::Result<()> {
        for (i, m) in self.merges.iter().enumerate() {
            let c = match m.chooser {
                Chooser::Global => self.languages,
                Chooser::Language(l) => l,
            };
            writeln!(w, "{i}\t{c}\t{}", m.score)?;
        }
        Ok(())
    }

    /// The merges as (left, right) pairs.
    pub fn pairs(&self) -> Vec<(String, String)> {
        self.merges.iter().map(|m| (m.left.clone(), m.right.clone())).collect()
    }
}

#[inline]
fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}
#[inline]
fn unkey(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, k as u32)
}

/// A queue entry: count (or bound), the pair's strings for ties, the pair.
struct E {
    c: i64,
    l: CS,
    r: CS,
    p: u64,
}
impl PartialEq for E {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for E {}
impl PartialOrd for E {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for E {
    /// As the original code: max(stats, key=lambda x: (stats[x][col], x)), so ties go to the larger pair of strings
    /// (str order == UTF-8 byte order).
    fn cmp(&self, o: &Self) -> Ordering {
        let t = self.l.as_bytes().cmp(o.l.as_bytes()).then_with(|| self.r.as_bytes().cmp(o.r.as_bytes()));
        self.c.cmp(&o.c).then(t)
    }
}

/// Scores of columns with sources are integers in units of 1 / 2^FIX, so that sums do not depend on their order.
const FIX: u32 = 20;

/// The counts of one column in one shard. `sa`: the queue is by the source-aware score. `ub`: the last exact score
/// of a pair plus all the raw counts it gained since then (a bound: n^beta grows by at most 1 per occurrence), and
/// whether it is still exact.
#[derive(Default)]
struct Col {
    m: FxMap<u64, i64>,
    h: BinaryHeap<E>,
    ok: bool,
    sa: bool,
    ub: FxMap<u64, (i64, bool)>,
}

impl Col {
    fn entry(names: &[CS], k: u64, c: i64) -> E {
        let (a, b) = unkey(k);
        E { c, l: names[a as usize].clone(), r: names[b as usize].clone(), p: k }
    }
    /// Count change d != 0 for pair k; pairs that grew are queued.
    #[inline]
    fn upd(&mut self, names: &[CS], k: u64, d: i64) {
        self.ok = false;
        let v = self.m.entry(k).or_insert(0);
        *v += d;
        let nv = *v;
        if nv <= 0 {
            self.m.remove(&k);
        } else if d > 0 {
            self.h.push(Col::entry(names, k, nv));
        }
    }
    /// As `upd`, for a column with source-aware scores: raw count change d, of which `pos` is the sum of the
    /// increases.
    fn upd_sa(&mut self, names: &[CS], k: u64, d: i64, pos: i64) {
        self.ok = false;
        let v = self.m.entry(k).or_insert(0);
        *v += d;
        if *v <= 0 {
            self.drop_pair(k);
            return;
        }
        if let Some(u) = self.ub.get_mut(&k) {
            u.0 += pos << FIX;
            u.1 = false;
        }
        if pos > 0 {
            let c = self.val(k);
            self.h.push(Col::entry(names, k, c));
        }
    }
    /// What the queue is ordered by: the raw count, or a bound of the source-aware score (exact if `exact`).
    #[inline]
    fn val(&self, k: u64) -> i64 {
        let c = self.m.get(&k).copied().unwrap_or(0);
        if !self.sa {
            return c;
        }
        let c = c << FIX;
        self.ub.get(&k).map_or(c, |u| u.0.min(c))
    }
    fn exact(&self, k: u64) -> bool {
        !self.sa || self.ub.get(&k).is_some_and(|u| u.1)
    }
    fn drop_pair(&mut self, k: u64) {
        if self.m.remove(&k).is_some() {
            self.ok = false;
        }
        if self.sa {
            self.ub.remove(&k);
        }
    }
    fn compact(&mut self, names: &[CS]) {
        if self.h.len() > 4 * self.m.len() + 4096 {
            self.h = self.m.keys().map(|&k| Col::entry(names, k, self.val(k))).collect();
        }
    }
    /// Repair stale entries until the top has its exact count; false when empty.
    fn top(&mut self, names: &[CS]) -> bool {
        if self.ok {
            return !self.h.is_empty();
        }
        self.ok = true;
        while let Some(e) = self.h.peek() {
            let cur = self.val(e.p);
            if cur == e.c {
                return true;
            }
            let e = self.h.pop().expect("peeked");
            if cur > 0 {
                self.h.push(Col::entry(names, e.p, cur));
            }
        }
        false
    }
}

/// Pairs are spread over shards by hash, so that count updates run in parallel whatever the column.
const NSH: usize = 64;
#[inline]
fn sh(k: u64) -> usize {
    (k.wrapping_mul(K) >> 58) as usize
}
/// Per shard: count changes (pair, word | NEG) and births (pair, slot).
type Out = Vec<(Vec<(u64, u32)>, Vec<(u64, u32)>)>;
fn new_out() -> Out {
    (0..NSH).map(|_| (Vec::new(), Vec::new())).collect()
}

/// What the shards need to turn word events into column counts.
struct Words<'a> {
    wd: &'a [u64],
    gcol: usize,
}

/// The pairs of one shard: their counts per column and their occurrences in the training corpus.
struct Shard {
    cols: Vec<Col>,
    occ: FxMap<u64, Vec<u32>>,
    b: Vec<(u64, u32)>,
    d: Vec<i64>,
    p: Vec<i64>,
    t: Vec<usize>,
}

impl Shard {
    /// Take in this shard's part of the outputs.
    fn apply(&mut self, s: usize, outs: &[Out], names: &[CS], w: &Words) {
        let mut b = std::mem::take(&mut self.b);
        for o in outs {
            b.extend_from_slice(&o[s].0);
            for &(k, at) in &o[s].1 {
                self.occ.entry(k).or_default().push(at);
            }
        }
        self.take(&mut b, names, w);
        self.b = b;
    }
    /// Count changes (pair, word | NEG), in any order.
    fn take(&mut self, b: &mut Vec<(u64, u32)>, names: &[CS], w: &Words) {
        if b.is_empty() {
            return;
        }
        b.sort_unstable_by_key(|x| x.0);
        if self.d.len() <= w.gcol {
            self.d = vec![0; w.gcol + 1];
            self.p = vec![0; w.gcol + 1];
        }
        let mut i = 0;
        while i < b.len() {
            let k = b[i].0;
            while i < b.len() && b[i].0 == k {
                let x = b[i].1;
                let wd = (x & !NEG) as usize;
                let sg = if x & NEG != 0 { -1 } else { 1 };
                if self.d[w.gcol] == 0 {
                    self.t.push(w.gcol);
                }
                let (tot, ls) = rec(w.wd, wd);
                self.d[w.gcol] += sg * tot;
                if sg > 0 {
                    self.p[w.gcol] += tot;
                }
                for &x in ls {
                    let (c, n) = lang(x);
                    if self.d[c] == 0 {
                        self.t.push(c);
                    }
                    self.d[c] += sg * n;
                    if sg > 0 {
                        self.p[c] += n;
                    }
                }
                i += 1;
            }
            for &c in &self.t {
                let d = std::mem::replace(&mut self.d[c], 0);
                let p = std::mem::replace(&mut self.p[c], 0);
                if self.cols[c].sa {
                    self.cols[c].upd_sa(names, k, d, p);
                } else if d != 0 {
                    self.cols[c].upd(names, k, d);
                }
            }
            self.t.clear();
        }
        b.clear();
        for c in &mut self.cols {
            c.compact(names);
        }
    }
}

/// Best (pair, count) of column c over all shards.
fn best(shards: &mut [Shard], c: usize, names: &[CS]) -> Option<(u64, i64)> {
    let mut bi: Option<usize> = None;
    for i in 0..NSH {
        if !shards[i].cols[c].top(names) {
            continue;
        }
        if bi.is_none_or(|j| shards[i].cols[c].h.peek() > shards[j].cols[c].h.peek()) {
            bi = Some(i);
        }
    }
    bi.and_then(|i| shards[i].cols[c].h.peek().map(|e| (e.p, e.c)))
}

/// The sources of the columns that have them. A word's record in `wd` ends with the range of its (source, count)
/// in `sv`.
struct Src {
    beta: f64,
    pw: Vec<i64>,
    col: Vec<u16>,
    sv: Vec<(u32, u32)>,
    acc: Vec<std::sync::atomic::AtomicU32>,
    w: Vec<i64>,
    par: usize,
    n_eval: usize,
    n_entries: usize,
    secs: f64,
}

impl Src {
    fn new(beta: f64, col: Vec<u16>, sv: Vec<(u32, u32)>, w: Vec<i64>, par: usize) -> Src {
        let acc = (0..col.len()).map(|_| Default::default()).collect();
        let pw = (0..1 << 16).map(|n| Src::fix(n, beta)).collect();
        Src { beta, pw, col, sv, acc, w, par, n_eval: 0, n_entries: 0, secs: 0.0 }
    }
    /// n^beta in fixed point (0 for n = 0).
    fn fix(n: u32, beta: f64) -> i64 {
        if n == 0 {
            0
        } else {
            ((n as f64).powf(beta) * (1u64 << FIX) as f64).round() as i64
        }
    }
    #[inline]
    fn pow(&self, n: u32) -> i64 {
        self.pw.get(n as usize).copied().unwrap_or_else(|| Src::fix(n, self.beta))
    }
    /// Count the exact scores of pair k in all columns with sources, from its occurrences that are still there (the
    /// list keeps only those). Returns false if the raw count of the occurrences is not the one of the global column.
    fn eval(&mut self, k: u64, sd: &mut Shard, c: &Corpus, gcol: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = Instant::now();
        let par = self.par;
        let (a, b) = unkey(k);
        let mut occ = sd.occ.remove(&k).unwrap_or_default();
        let live = |p: &u32| {
            let p = *p as usize;
            c.tok[p] == a && c.ln[p] & HI == 0 && {
                let q = p + c.ln[p] as usize;
                q < c.tok.len() && c.tok[q] == b && c.ln[q] & HI == 0
            }
        };
        if occ.len() >= par {
            occ = occ.into_par_iter().filter(|p| live(p)).collect();
            occ.par_sort_unstable();
        } else {
            occ.retain(|p| live(p));
            occ.sort_unstable();
        }
        occ.dedup();
        let range = |p: u32| {
            let o = c.wo[p as usize] as usize;
            let e = o + 1 + (c.wd[o] >> 56) as usize;
            (c.wd[e] as usize, c.wd[e + 1] as usize)
        };
        let me = &*self;
        let add = |ps: &[u32]| {
            let (mut seen, mut raw) = (Vec::new(), 0i64);
            for &p in ps {
                raw += rec(&c.wd, c.wo[p as usize] as usize).0;
                let (x, y) = range(p);
                for &(s, n) in &me.sv[x..y] {
                    if me.acc[s as usize].fetch_add(n, Relaxed) == 0 {
                        seen.push(s);
                    }
                }
            }
            (seen, raw)
        };
        let take = |seen: &[u32]| {
            let mut v = vec![0i64; gcol];
            for &s in seen {
                v[me.col[s as usize] as usize] += me.pow(me.acc[s as usize].swap(0, Relaxed));
            }
            v
        };
        let n: usize = occ
            .iter()
            .map(|&p| {
                let (x, y) = range(p);
                y - x
            })
            .sum();
        let (v, raw) = if n < par {
            let (seen, raw) = add(&occ);
            (take(&seen), raw)
        } else {
            // all counts first, then the powers: every source is in one list only (the thread that saw it first)
            let parts: Vec<(Vec<u32>, i64)> =
                occ.par_chunks((occ.len() / (rayon::current_num_threads() * 8)).max(1)).map(add).collect();
            let raw = parts.iter().map(|x| x.1).sum();
            let v = parts.par_iter().map(|x| take(&x.0)).reduce(
                || vec![0i64; gcol],
                |mut a, b| {
                    for i in 0..gcol {
                        a[i] += b[i];
                    }
                    a
                },
            );
            (v, raw)
        };
        let mut g = 0i64;
        for l in 0..gcol {
            let x = if sd.cols[l].sa { v[l] * self.w[l] } else { sd.cols[l].m.get(&k).copied().unwrap_or(0) << FIX };
            g += x;
            if sd.cols[l].sa && sd.cols[l].m.contains_key(&k) {
                sd.cols[l].ub.insert(k, (x, true));
                sd.cols[l].ok = false;
            }
        }
        let ok = sd.cols[gcol].m.get(&k) == Some(&raw);
        sd.cols[gcol].ub.insert(k, (g, true));
        sd.cols[gcol].ok = false;
        sd.occ.insert(k, occ);
        self.n_eval += 1;
        self.n_entries += n;
        self.secs += t0.elapsed().as_secs_f64();
        ok
    }
}

/// Merge (a, b) -> id at the slots `occ` (first slots of the left token) where it is still there. `tok` / `ln` are
/// the slots from `base` on. `out(pair, sign, slot)` gets the pair count changes, `hit(slot)` each merge made.
#[inline]
fn merge(
    tok: &mut [u32],
    ln: &mut [u32],
    base: usize,
    occ: &[u32],
    (a, b, id): (u32, u32, u32),
    out: &mut impl FnMut(u64, i64, u32),
    hit: &mut impl FnMut(u32),
) {
    let n = tok.len();
    for &p0 in occ {
        let p = p0 as usize - base;
        if tok[p] != a || ln[p] & HI != 0 {
            continue;
        }
        let q = p + ln[p] as usize;
        if q >= n || tok[q] != b || ln[q] & HI != 0 {
            continue;
        }
        let e = q + ln[q] as usize - 1;
        let at = |x: usize| (base + x) as u32;
        hit(at(p));
        out(key(a, b), -1, at(p));
        let l = tok[p - 1];
        if l != SEP {
            let pl = p - (ln[p - 1] & !HI) as usize;
            out(key(l, a), -1, at(pl));
            out(key(l, id), 1, at(pl));
        }
        let r = if e + 1 < n { tok[e + 1] } else { SEP };
        if r != SEP {
            out(key(b, r), -1, at(q));
            out(key(id, r), 1, at(p));
        }
        let len = ln[p] + ln[q];
        tok[q - 1] = DEAD;
        tok[q] = DEAD;
        tok[p] = id;
        tok[e] = id;
        ln[p] = len;
        ln[e] = len | HI;
    }
}

/// The corpus cut at `cuts`, each chunk with the slot it starts at.
fn chunks<'a>(tok: &'a mut [u32], ln: &'a mut [u32], cuts: &[usize]) -> Vec<(usize, &'a mut [u32], &'a mut [u32])> {
    let mut v = Vec::with_capacity(cuts.len());
    let (mut rt, mut rl) = (tok, ln);
    for k in 0..cuts.len() - 1 {
        let (ht, tt) = std::mem::take(&mut rt).split_at_mut(cuts[k + 1] - cuts[k]);
        let (hl, tl) = std::mem::take(&mut rl).split_at_mut(cuts[k + 1] - cuts[k]);
        v.push((cuts[k], ht, hl));
        rt = tt;
        rl = tl;
    }
    v
}

type Events = Vec<(u64, i64, u32)>;

/// Merge in the dev corpus at `occ`; returns the events (pair, sign, slot) and the hits.
fn merge_all(c: &mut Corpus, occ: &mut [u32], rule: (u32, u32, u32), par: usize) -> (Events, Vec<u32>) {
    if rule.0 == rule.1 || occ.len() < par {
        if rule.0 == rule.1 {
            occ.sort_unstable();
        }
        let (mut ev, mut hits) = (Vec::new(), Vec::new());
        merge(&mut c.tok, &mut c.ln, 0, occ, rule, &mut |k, s, at| ev.push((k, s, at)), &mut |at| hits.push(at));
        return (ev, hits);
    }
    occ.par_sort_unstable();
    let cuts = c.cuts.clone();
    let res: Vec<(Events, Vec<u32>)> = chunks(&mut c.tok, &mut c.ln, &cuts)
        .into_par_iter()
        .map(|(base, t, l)| {
            let end = base + t.len();
            let from = occ.partition_point(|&p| (p as usize) < base);
            let to = occ.partition_point(|&p| (p as usize) < end);
            let (mut ev, mut hits) = (Vec::new(), Vec::new());
            merge(t, l, base, &occ[from..to], rule, &mut |k, s, at| ev.push((k, s, at)), &mut |at| hits.push(at));
            (ev, hits)
        })
        .collect();
    let (mut ev, mut hits) = (Vec::new(), Vec::new());
    for (e, h) in res {
        ev.extend(e);
        hits.extend(h);
    }
    (ev, hits)
}

/// Merge in the training corpus at `occ`: count changes go straight to the shards, per column.
fn merge_train(c: &mut Corpus, occ: &mut [u32], rule: (u32, u32, u32), par: usize) -> Vec<Out> {
    let wid = &c.wo;
    // for a != b every (a, b) goes, its counts are dropped as a whole afterwards
    let gone = if rule.0 != rule.1 { key(rule.0, rule.1) } else { u64::MAX };
    let run = |t: &mut [u32], l: &mut [u32], base: usize, o: &[u32]| {
        let mut out = new_out();
        merge(
            t,
            l,
            base,
            o,
            rule,
            &mut |k, sg, at| {
                if k == gone {
                    return;
                }
                let w = wid[at as usize];
                let v = &mut out[sh(k)];
                v.0.push((k, if sg < 0 { w | NEG } else { w }));
                if sg > 0 {
                    v.1.push((k, at));
                }
            },
            &mut |_| {},
        );
        out
    };
    if rule.0 == rule.1 || occ.len() < par {
        if rule.0 == rule.1 {
            occ.sort_unstable();
        }
        return vec![run(&mut c.tok, &mut c.ln, 0, occ)];
    }
    occ.par_sort_unstable();
    let cuts = c.cuts.clone();
    chunks(&mut c.tok, &mut c.ln, &cuts)
        .into_par_iter()
        .map(|(base, t, l)| {
            let end = base + t.len();
            let from = occ.partition_point(|&p| (p as usize) < base);
            let to = occ.partition_point(|&p| (p as usize) < end);
            run(t, l, base, &occ[from..to])
        })
        .collect()
}

/// The window rule: the language with the most dev tokens among those that chose at most a share `thr` of the
/// window. None if every language chose more (only possible with a small alpha).
fn select_window(lengths: &[i64], hist: &VecDeque<usize>, thr: f64, window: usize) -> Option<usize> {
    let mut mask = vec![true; lengths.len()];
    loop {
        let mut best: Option<usize> = None;
        for i in 0..lengths.len() {
            if mask[i] && best.is_none_or(|b| lengths[i] > lengths[b]) {
                best = Some(i);
            }
        }
        let b = best?;
        let cnt = hist.iter().filter(|&&x| x == b).count();
        if cnt as f64 / window as f64 <= thr {
            return Some(b);
        }
        mask[b] = false;
    }
}

fn check(langs: &[Language], cfg: &Config) -> Result<()> {
    if langs.is_empty() {
        return Err(Error::input("no languages"));
    }
    if langs.iter().any(|l| l.weight < 1) {
        return Err(Error::input("training weights must be integers >= 1"));
    }
    if langs.iter().any(|l| l.sources.is_some()) && !(cfg.beta > 0.0 && cfg.beta <= 1.0) {
        return Err(Error::input(format!("beta must be in (0, 1], not {}", cfg.beta)));
    }
    if let Variant::Window { window, alpha } = cfg.variant {
        if window == 0 || alpha.is_nan() || alpha <= 0.0 {
            return Err(Error::input("the window variant needs window >= 1 and alpha > 0"));
        }
    }
    if cfg.min_frequency < 0 {
        return Err(Error::input("min_frequency must be >= 0"));
    }
    Ok(())
}

/// Learn the merges of parity-aware BPE on the word counts of `langs`.
///
/// With one language, or with `global_merges >= merges`, this is plain BPE (ties go to the larger pair of
/// strings, as in the original parity-aware BPE code).
pub fn train(langs: &[Language], cfg: &Config) -> Result<Trained> {
    check(langs, cfg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build()
        .map_err(|e| Error::input(format!("could not start {} threads: {e}", cfg.threads)))?;
    pool.install(|| run(langs, cfg))
}

fn run(langs: &[Language], cfg: &Config) -> Result<Trained> {
    let t0 = Instant::now();
    let log = cfg.log_every > 0;
    let par = cfg.parallel_threshold.max(1);
    let nl = langs.len();
    let gcol = nl;
    let ncol = nl + 1;
    let mut syms = Syms::new();
    let weights: Vec<i64> = langs.iter().map(|l| l.weight as i64).collect();
    let any_src = langs.iter().any(|l| l.sources.is_some());
    let train_texts: Vec<Named> = langs.iter().map(|l| (l.train.name.as_str(), l.train.text.as_str())).collect();
    let src_texts: Vec<Option<Named>> = if any_src {
        langs.iter().map(|l| l.sources.as_ref().map(|s| (s.name.as_str(), s.text.as_str()))).collect()
    } else {
        Vec::new()
    };
    let built = build(&train_texts, &src_texts, &weights, &mut syms)?;
    let mut tr = built.corpus;
    let sa_col: Vec<bool> = (0..ncol).map(|c| any_src && (c == gcol || langs[c].sources.is_some())).collect();
    let mut src = if any_src {
        if log {
            eprintln!(
                "source-aware counts: beta {}, {} languages with sources, {} sources, {} (word, source) counts",
                cfg.beta,
                sa_col.iter().filter(|&&x| x).count() - 1,
                built.src_col.len(),
                built.sv.len()
            );
        }
        Some(Src::new(cfg.beta, built.src_col, built.sv, weights.clone(), par))
    } else {
        None
    };
    let dev_texts: Vec<Named> = langs.iter().map(|l| (l.dev.name.as_str(), l.dev.text.as_str())).collect();
    let dbuilt = build(&dev_texts, &[], &[], &mut syms)?;
    let mut dv = dbuilt.corpus;
    let mut lengths = dbuilt.lengths;
    // initial pairs: births per chunk and shard, then each shard takes its own
    type Births = (Vec<FxMap<u64, Vec<u32>>>, Vec<FxMap<(u64, u32), i64>>);
    let births: Vec<Births> = tr
        .cuts
        .par_windows(2)
        .map(|w| {
            let mut v: Vec<FxMap<u64, Vec<u32>>> = vec![FxMap::default(); NSH];
            let mut m: Vec<FxMap<(u64, u32), i64>> = vec![FxMap::default(); NSH];
            for p in w[0].max(1)..w[1].min(tr.tok.len() - 1) {
                if tr.tok[p] != SEP && tr.tok[p + 1] != SEP {
                    let k = key(tr.tok[p], tr.tok[p + 1]);
                    let s = sh(k);
                    v[s].entry(k).or_default().push(p as u32);
                    let (t, ls) = rec(&tr.wd, tr.wo[p] as usize);
                    *m[s].entry((k, gcol as u32)).or_insert(0) += t;
                    for &x in ls {
                        let (l, n) = lang(x);
                        *m[s].entry((k, l as u32)).or_insert(0) += n;
                    }
                }
            }
            (v, m)
        })
        .collect();
    let mut shards: Vec<Shard> = (0..NSH)
        .into_par_iter()
        .map(|s| {
            let mut sd = Shard {
                cols: (0..ncol).map(|c| Col { sa: sa_col[c], ..Default::default() }).collect(),
                occ: FxMap::default(),
                b: Vec::new(),
                d: Vec::new(),
                p: Vec::new(),
                t: Vec::new(),
            };
            let mut m: FxMap<(u64, u32), i64> = FxMap::default();
            for (v, cm) in &births {
                for (&k, ps) in &v[s] {
                    sd.occ.entry(k).or_default().extend_from_slice(ps);
                }
                for (&k, &c) in &cm[s] {
                    *m.entry(k).or_insert(0) += c;
                }
            }
            for ((k, c), d) in m {
                let c = &mut sd.cols[c as usize];
                if c.sa {
                    c.upd_sa(&syms.s, k, d, d);
                } else {
                    c.upd(&syms.s, k, d);
                }
            }
            sd
        })
        .collect();
    drop(births);
    let mut docc: FxMap<u64, Vec<u32>> = FxMap::default();
    for p in 1..dv.tok.len().saturating_sub(1) {
        if dv.tok[p] != SEP && dv.tok[p + 1] != SEP {
            docc.entry(key(dv.tok[p], dv.tok[p + 1])).or_default().push(p as u32);
        }
    }
    if log {
        let npairs: usize = shards.iter().map(|x| x.cols[gcol].m.len()).sum();
        eprintln!(
            "setup {:.1} s: {} train words, {} train slots, {} dev words, {} pairs, {} symbols, {} threads",
            t0.elapsed().as_secs_f64(),
            tr.words,
            tr.tok.len(),
            dv.words,
            npairs,
            syms.s.len(),
            rayon::current_num_threads()
        );
    }
    let first_new = syms.s.len();
    let mut merges: Vec<Merge> = Vec::new();
    let thr = match cfg.variant {
        Variant::Window { alpha, .. } => alpha / (if cfg.global_merges > 0 { ncol } else { nl }) as f64,
        Variant::Base => 0.0,
    };
    let window = match cfg.variant {
        Variant::Window { window, .. } => window,
        Variant::Base => 0,
    };
    let mut hist: VecDeque<usize> = VecDeque::with_capacity(window);
    let dec = byte_decoder();
    let mut wc_bad: HashSet<u64> = HashSet::new();
    let mut n_wc_skips = 0usize;
    let mut stop = Stop::Merges;
    while merges.len() < cfg.merges {
        if cfg.max_new_tokens.is_some_and(|n| syms.s.len() - first_new >= n) {
            stop = Stop::NewTokens;
            break;
        }
        let it = merges.len();
        let col = if it < cfg.global_merges {
            gcol
        } else if let Variant::Window { .. } = cfg.variant {
            let Some(c) = select_window(&lengths, &hist, thr, window) else {
                return Err(Error::input(format!(
                    "window variant: at merge {it} every language chose more than its share of the window; use a \
                     larger alpha (alpha >= 2 always works)"
                )));
            };
            if hist.len() == window {
                hist.pop_front();
            }
            hist.push_back(c);
            c
        } else {
            let mut b = 0;
            for i in 1..nl {
                if lengths[i] > lengths[b] {
                    b = i;
                }
            }
            b
        };
        // The best pair that may be merged. A pair against the whole-characters rule leaves the counts of all
        // columns; it can come back with a partial count when a neighbouring merge creates it, and then it is
        // removed again.
        let fix = if sa_col[col] { FIX } else { 0 };
        let sel = loop {
            match best(&mut shards, col, &syms.s) {
                Some(b) if b.1 >= cfg.min_frequency << fix => {
                    let (x, y) = unkey(b.0);
                    let wc = cfg.whole_chars
                        && (wc_bad.contains(&b.0) || {
                            let joined = format!("{}{}", syms.s[x as usize], syms.s[y as usize]);
                            !whole_chars_ok(&joined, &dec)
                        });
                    if wc {
                        let sd = &mut shards[sh(b.0)];
                        for c in &mut sd.cols {
                            c.drop_pair(b.0);
                        }
                        wc_bad.insert(b.0);
                        n_wc_skips += 1;
                        continue;
                    }
                    let sd = &mut shards[sh(b.0)];
                    if !sd.cols[col].exact(b.0) {
                        // the top of the queue is only a bound: count the exact score, then look again
                        let src = src.as_mut().ok_or_else(|| Error::Internal("a bound without sources".into()))?;
                        if !src.eval(b.0, sd, &tr, gcol) {
                            return Err(Error::Internal(format!(
                                "the occurrences of {} {} do not give its count",
                                syms.s[x as usize], syms.s[y as usize]
                            )));
                        }
                        continue;
                    }
                    break Some((b.0, b.1 >> fix));
                }
                _ => break None,
            }
        };
        let chooser = if col == gcol { Chooser::Global } else { Chooser::Language(col) };
        let Some((pair, cnt)) = sel else {
            if log {
                let who = if col == gcol { "all languages together" } else { langs[col].name.as_str() };
                eprintln!("no pair of {who} occurs at least {} times: stopping", cfg.min_frequency);
            }
            stop = Stop::MinFrequency(chooser);
            break;
        };
        let (x, y) = unkey(pair);
        merges.push(Merge {
            left: syms.s[x as usize].to_string(),
            right: syms.s[y as usize].to_string(),
            chooser,
            score: cnt,
        });
        let s = {
            let mut s = syms.s[x as usize].clone();
            s.push_str(&syms.s[y as usize]);
            s
        };
        let m = syms.get(&s);
        // training words
        let mut o = shards[sh(pair)].occ.remove(&pair).unwrap_or_default();
        let big = o.len() >= par;
        let outs = merge_train(&mut tr, &mut o, (x, y, m), par);
        drop(o);
        let names = &syms.s[..];
        let wds = Words { wd: &tr.wd, gcol };
        if x != y {
            let sd = &mut shards[sh(pair)];
            for c in &mut sd.cols {
                c.drop_pair(pair);
            }
        }
        if big {
            shards.par_iter_mut().enumerate().for_each(|(s, sd)| sd.apply(s, &outs, names, &wds));
        } else {
            for (s, sd) in shards.iter_mut().enumerate() {
                sd.apply(s, &outs, names, &wds);
            }
        }
        drop(outs);
        // dev words: only the lengths matter
        let mut o = docc.remove(&pair).unwrap_or_default();
        let (ev, hits_dv) = merge_all(&mut dv, &mut o, (x, y, m), par);
        for &(k, sg, at) in &ev {
            if sg > 0 {
                docc.entry(k).or_default().push(at);
            }
        }
        for &at in &hits_dv {
            for &x in rec(&dv.wd, dv.wo[at as usize] as usize).1 {
                let (l, n) = lang(x);
                lengths[l] -= n;
            }
        }
        let done = merges.len();
        if log && (done == 1 || done % cfg.log_every == 0) {
            eprintln!("parity-aware BPE: {done} merges, {:.1} s", t0.elapsed().as_secs_f64());
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    if log {
        eprintln!("done: {} merges in {seconds:.1} s", merges.len());
        if let Some(s) = &src {
            eprintln!(
                "source-aware counts: {} scores counted ({:.2} per merge, {} (word, source) counts read) in {:.1} s",
                s.n_eval,
                s.n_eval as f64 / merges.len().max(1) as f64,
                s.n_entries,
                s.secs
            );
        }
        if cfg.whole_chars {
            eprintln!("whole chars: {} pairs never merged, {n_wc_skips} skips", wc_bad.len());
        }
    }
    Ok(Trained { merges, new_tokens: syms.s.len() - first_new, languages: nl, stop, seconds })
}
