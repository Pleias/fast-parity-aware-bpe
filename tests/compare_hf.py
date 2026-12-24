"""Checks of `pafast` against Hugging Face tokenizers 0.23.3. Run from the repository root after `cargo build --release`:

    uv run python tests/compare_hf.py [--bin target/release/pafast] [--seeds 8] [--work /tmp/pafast-checks]

1. Parity-aware BPE: `pafast train` and HF `ParityBpeTrainer` learn the same merges from the same random multilingual
   text (.txt and .jsonl files), for several seeds, sizes and numbers of languages; base and window variants, with
   and without global merges (the window variant only without them: with global merges, HF uses the share
   alpha / languages and the original code alpha / (languages + 1); see compare_original.py).
2. Plain BPE: with one language, and with every merge global (`--bpe`), the same merges as HF `ParityBpeTrainer`;
   and the same merges as HF `BpeTrainer` up to the first tie. (`BpeTrainer` breaks ties by token id, the original
   parity-aware code and `ParityBpeTrainer` by the strings of the pair. At the first difference, the script checks
   that both pairs have the highest count.)
3. The written tokenizer.json loads with `tokenizers.Tokenizer.from_file` and `transformers.AutoTokenizer`, gives the
   same tokens as the tokenizer trained by HF, and decodes every text back to its NFC form.

Our runs use --no-whole-chars (HF has no whole-characters rule) and the same --min-frequency as HF.
Exit code 1 if a check fails.
"""

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer, ParityBpeTrainer

sys.path.insert(0, str(Path(__file__).parent))
import corpus  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> bool:
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILS.append(what)
    return ok


def pafast(binary: str, out: Path, train: list[Path], dev: list[Path], args: list[str]) -> list[tuple[str, str]]:
    cmd = [binary, "train", "--train", *map(str, train), "--out", str(out), "--quiet", "--no-whole-chars", *args]
    if dev:
        cmd += ["--dev", *map(str, dev)]
    subprocess.run(cmd, check=True)
    return merges_of(json.loads((out / "tokenizer.json").read_text(encoding="utf-8")))


def merges_of(spec: dict) -> list[tuple[str, str]]:
    return [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in spec["model"]["merges"]]


def hf_pipeline(spec: dict) -> Tokenizer:
    """An empty HF tokenizer with the pipeline of our tokenizer.json (NFC, Split(script regex), ByteLevel)."""
    assert spec["normalizer"]["type"] == "NFC", spec["normalizer"]
    pts = spec["pre_tokenizer"]["pretokenizers"]
    assert pts[0]["type"] == "Split" and pts[0]["behavior"] == "Isolated" and pts[1]["type"] == "ByteLevel"
    assert pts[1]["add_prefix_space"] is False and pts[1]["use_regex"] is False
    tok = Tokenizer(BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pts[0]["pattern"]["Regex"]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def first_diff(a, b) -> int | None:
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)


def words_of(tok: Tokenizer, texts: list[str]) -> Counter:
    c = Counter()
    for t in texts:
        c.update(w for w, _ in tok.pre_tokenizer.pre_tokenize_str(tok.normalizer.normalize_str(t)))
    return c


def pair_counts_after(words: Counter, merges: list[tuple[str, str]]) -> Counter:
    """Pair counts after the merges (applied by rank, which equals applying them one after the other)."""
    alphabet = sorted({ch for w in words for ch in w})
    vocab = {c: i for i, c in enumerate(alphabet)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    model = BPE(vocab=vocab, merges=list(merges))
    pairs = Counter()
    for w, n in words.items():
        toks = [t.value for t in model.tokenize(w)]
        for x, y in zip(toks, toks[1:]):
            pairs[(x, y)] += n
    return pairs


def compare_with_ties(ours, theirs, words: Counter, label: str):
    k = first_diff(ours, theirs)
    n = min(len(ours), len(theirs))
    if k is None:
        return check(n > 0, f"{label}: {n} merges identical")
    pc = pair_counts_after(words, ours[:k])
    top = max(pc.values())
    tie = pc[ours[k]] == pc[theirs[k]] == top
    return check(tie, f"{label}: identical for the first {k} of {n} merges, then a tie at count {top} "
                      f"(ours {ours[k]}, BpeTrainer {theirs[k]})" if tie else
                 f"{label}: differ at merge {k}: ours {ours[k]} ({pc[ours[k]]}), theirs {theirs[k]} ({pc[theirs[k]]}), "
                 f"top count {top}")


def roundtrip(out: Path, texts: list[str], hf_tok: Tokenizer | None, label: str):
    from transformers import AutoTokenizer

    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    auto = AutoTokenizer.from_pretrained(str(out))
    ok_dec = ok_auto = ok_same = True
    for t in texts:
        enc = tok.encode(t)
        want = unicodedata.normalize("NFC", t)
        ok_dec &= tok.decode(enc.ids) == want
        ids = auto(t, add_special_tokens=False)["input_ids"]
        ok_auto &= ids == enc.ids and auto.decode(ids) == want
        if hf_tok is not None:
            ok_same &= hf_tok.encode(t).tokens == enc.tokens
    check(ok_dec, f"{label}: Tokenizer.from_file decodes {len(texts)} texts back to their NFC form")
    check(ok_auto, f"{label}: transformers {type(auto).__name__} gives the same ids and decodes back")
    if hf_tok is not None:
        check(ok_same, f"{label}: same tokens as the HF-trained tokenizer")


def parity_case(binary, work, seed, n_langs, size, vocab, variant, glob):
    root = work / f"p{seed}"
    names, train, dev = corpus.make(root / "data", seed, n_langs, size, max(size // 20, 4000))
    label = f"seed {seed}: {n_langs} languages x {size // 1000} kB, vocab {vocab}, {variant}, global {glob}"
    print(label, flush=True)
    args = ["--vocab-size", str(vocab), "--variant", variant, "--global-merges", str(glob), "--min-frequency", "2",
            "--window-size", "50", "--alpha", "2"]
    t0 = time.time()
    ours = pafast(binary, root / "ours", train, dev, args)
    t1 = time.time()
    spec = json.loads((root / "ours" / "tokenizer.json").read_text(encoding="utf-8"))
    tok = hf_pipeline(spec)
    trainer = ParityBpeTrainer(num_merges=len(ours), variant=variant, min_frequency=2, global_merges=glob,
                               window_size=50, alpha=2.0, show_progress=False)
    trainer.train_from_iterator(tok, train_iterators=[corpus.documents(p) for p in train],
                                dev_iterators=[corpus.documents(p) for p in dev])
    t2 = time.time()
    theirs = merges_of(json.loads(tok.to_str()))
    k = first_diff(ours, theirs)
    check(ours == theirs, f"{len(ours)} merges, same as ParityBpeTrainer ({t1 - t0:.1f} s ours, {t2 - t1:.1f} s HF)"
          if ours == theirs else f"{label}: differ at merge {k}: {ours[k] if k is not None else ''} | "
                                 f"{theirs[k] if k is not None else ''} ({len(ours)} vs {len(theirs)} merges)")
    texts = [d for p in dev for d in corpus.documents(p)] + [corpus.documents(train[0])[0][:20000]]
    roundtrip(root / "ours", texts, tok, "  tokenizer.json")


def bpe_case(binary, work, seed, n_langs, size, vocab):
    root = work / f"b{seed}"
    names, train, dev = corpus.make(root / "data", seed + 1000, n_langs, size, 4000)
    label = f"seed {seed}: plain BPE, {n_langs} language(s) x {size // 1000} kB, vocab {vocab}"
    print(label, flush=True)
    base = ["--vocab-size", str(vocab), "--min-frequency", "2"]
    texts = [d for p in train for d in corpus.documents(p)]
    if n_langs == 1:
        # parity-aware BPE with one language is BPE
        ours = pafast(binary, root / "ours", train, dev, base)
        spec = json.loads((root / "ours" / "tokenizer.json").read_text(encoding="utf-8"))
        tok = hf_pipeline(spec)
        ParityBpeTrainer(num_merges=len(ours), min_frequency=2, show_progress=False).train_from_iterator(
            tok, train_iterators=[texts], dev_iterators=[corpus.documents(dev[0])])
        check(ours == merges_of(json.loads(tok.to_str())), f"one language: {len(ours)} merges, same as ParityBpeTrainer")
        ours_bpe = pafast(binary, root / "ours_bpe", train, [], base + ["--bpe"])
        check(ours_bpe == ours, "one language: --bpe gives the same merges as the parity rule")
    else:
        ours = pafast(binary, root / "ours", train, [], base + ["--bpe"])
        spec = json.loads((root / "ours" / "tokenizer.json").read_text(encoding="utf-8"))
        tok = hf_pipeline(spec)
        ParityBpeTrainer(num_merges=len(ours), min_frequency=2, global_merges=len(ours),
                         show_progress=False).train_from_iterator(
            tok, train_iterators=[corpus.documents(p) for p in train], dev_iterators=[corpus.documents(p) for p in dev])
        check(ours == merges_of(json.loads(tok.to_str())),
              f"--bpe on {n_langs} languages: {len(ours)} merges, same as ParityBpeTrainer with global merges = all")
    hf = hf_pipeline(spec)
    hf.train_from_iterator(texts, trainer=BpeTrainer(vocab_size=vocab + 2000, min_frequency=2, show_progress=False))
    compare_with_ties(ours, merges_of(json.loads(hf.to_str())), words_of(hf, texts), "  BpeTrainer")
    roundtrip(root / "ours", texts[:50], None, "  tokenizer.json")


def special_tokens_case(binary, work):
    from transformers import AutoTokenizer

    root = work / "special"
    names, train, dev = corpus.make(root / "data", 7, 2, 60_000, 4000)
    specials = ["<|endoftext|>", "<pad>"]
    pafast(binary, root / "ours", train, dev, ["--vocab-size", "600", "--special-tokens", *specials])
    tok = Tokenizer.from_file(str(root / "ours" / "tokenizer.json"))
    auto = AutoTokenizer.from_pretrained(str(root / "ours"))
    print("special tokens", flush=True)
    check([tok.token_to_id(t) for t in specials] == [0, 1] and tok.get_vocab_size() == 600,
          "special tokens have ids 0 and 1; vocabulary size 600")
    t = corpus.documents(dev[0])[0][:300]
    enc = tok.encode(t + "<|endoftext|>")
    check(enc.ids[-1] == 0 and tok.decode(enc.ids, skip_special_tokens=True) == unicodedata.normalize("NFC", t),
          "a special token in the text is one id; decode skips it")
    check(auto.convert_tokens_to_ids("<pad>") == 1, "transformers finds the special tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/pafast")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--work", default="")
    a = ap.parse_args()
    work = Path(a.work or tempfile.mkdtemp(prefix="pafast-checks-"))
    print(f"work folder: {work}")
    rng = random.Random(0)
    print("\n== 1. parity-aware BPE against HF ParityBpeTrainer ==")
    for seed in range(a.seeds):
        n_langs = rng.choice([2, 3, 4, 6])
        size = rng.choice([50_000, 200_000, 800_000])
        vocab = rng.choice([600, 1500, 4000])
        variant = rng.choice(["base", "base", "window"])
        glob = 0 if variant == "window" else rng.choice([0, 0, 200])
        parity_case(a.bin, work, seed, n_langs, size, vocab, variant, glob)
    print("\n== 2. plain BPE ==")
    for seed in range(max(a.seeds // 2, 2)):
        bpe_case(a.bin, work, seed, 1 if seed % 2 == 0 else 3, rng.choice([100_000, 400_000]), rng.choice([800, 3000]))
    print("\n== 3. special tokens ==")
    special_tokens_case(a.bin, work)
    print(f"\n{len(FAILS)} failed checks" + ("" if not FAILS else ":\n  " + "\n  ".join(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
