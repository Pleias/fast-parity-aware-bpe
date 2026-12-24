"""Make the fixtures of tests/golden.rs: small random word-count files and the merges that the trainer this crate comes
from (rust/pafast of the Pleias baguettotron-tokenizer repository at commit b2998f6; its last
change is commit fc1156c) learns on them. tests/golden.rs checks that this crate learns the same merges and trace.

usage: python scripts/make_golden.py OLD_PAFAST_BINARY [tests/data/golden]
"""
import random
import shutil
import subprocess
import sys
from pathlib import Path

OLD = sys.argv[1]
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "tests/data/golden")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
EXTRA = ["éèü", "ждщы", "λμπ", "中文字", "😀🎉", "ãõç", "अनक"]


def enc(w):
    return "".join(B2U[b] for b in w.encode("utf-8"))


def corpus(rng, alpha, n):
    d = {}
    for _ in range(n):
        w = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 9)))
        if rng.random() < 0.3:
            w = " " + w
        d[enc(w)] = d.get(enc(w), 0) + rng.randint(1, 60)
    return d


def write_sources(p, d, rng):
    ns = rng.randint(3, 12)
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"#sources {ns}\n")
        for w, c in d.items():
            parts, left = {}, c
            while left > 0:
                k = rng.randint(1, left)
                s = rng.randrange(ns)
                parts[s] = parts.get(s, 0) + k
                left -= k
            f.write(w + " " + " ".join(f"{s}:{n}" for s, n in sorted(parts.items())) + "\n")


CASES = {
    "base": (4, [], ["--merges", "400"]),
    "window_global": (3, [], ["--merges", "400", "--variant", "window", "--window-size", "20", "--global-merges", "20"]),
    "hybrid_whole_chars_weights": (4, [], ["--merges", "400", "--global-merges", "100", "--whole-chars",
                                           "--train-weight", "2", "1", "3", "1"]),
    "sources": (3, [0, 2], ["--merges", "400", "--global-merges", "30", "--whole-chars", "--beta", "0.75"]),
    "sources_weights_window": (3, [1], ["--merges", "300", "--variant", "window", "--window-size", "20", "--beta",
                                        "0.5", "--train-weight", "1", "2", "1", "--min-frequency", "3"]),
    "bpe_one_language": (1, [], ["--merges", "500"]),
    "stop_at_min_frequency": (2, [], ["--merges", "100000", "--min-frequency", "4"]),
}

if OUT.exists():
    shutil.rmtree(OUT)
for seed, (name, (n_langs, with_src, args)) in enumerate(CASES.items()):
    d = OUT / name
    d.mkdir(parents=True)
    rng = random.Random(seed)
    tr, dv, src = [], [], []
    for l in range(n_langs):
        alpha = "abcde" + rng.choice(EXTRA) + "".join(chr(0x400 + 40 * l + k) for k in range(rng.randint(0, 3)))
        t, v = corpus(rng, alpha, 500), corpus(rng, alpha, 60)
        (d / f"train{l}.txt").write_text("".join(f"{w} {c}\n" for w, c in t.items()), encoding="utf-8")
        (d / f"dev{l}.txt").write_text("".join(f"{w} {c}\n" for w, c in v.items()), encoding="utf-8")
        tr.append(f"train{l}.txt")
        dv.append(f"dev{l}.txt")
        if l in with_src:
            write_sources(d / f"sources{l}.txt", t, rng)
            src.append(f"sources{l}.txt")
        else:
            src.append("-")
    full = ["--train", *tr, "--dev", *dv, *args]
    if with_src:
        full += ["--sources", *src]
    (d / "args.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
    subprocess.run([OLD, *full, "--out", "merges.txt", "--trace", "trace.tsv", "--log-every", "0"], cwd=d, check=True,
                   stderr=subprocess.DEVNULL)
    print(name, len((d / "merges.txt").read_text(encoding="utf-8").splitlines()) - 1, "merges")
