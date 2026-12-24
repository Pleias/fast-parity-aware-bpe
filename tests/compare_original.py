"""Checks of `pafast learn` against the original parity-aware BPE code (github.com/swiss-ai/parity-aware-bpe, MIT,
installed by the `original` dependency group at a fixed commit). Run from the repository root:

    uv run --group original python tests/compare_original.py [--bin target/release/pafast] [--seeds 40]

On random word-count files (several languages, shared and own characters): the same merges.txt as
`learn_bpe(..., is_dict=True)` (base variant) and `learn_bpe_moving_window(..., is_dict=True)` (window variant), with
0 or more global merges and several minimum frequencies, with the merges made in parallel or not (--parallel-threshold).
Also: --train-weight 2 gives the same merges as the original code on counts multiplied by 2.
Exit code 1 if a check fails.
"""

import argparse
import contextlib
import io
import logging
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from parity_aware_bpe import parity_aware_learn_bpe as P

logging.disable(logging.INFO)


def corpus(rng, alpha, n):
    d = {}
    for _ in range(n):
        w = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 9)))
        d[w] = d.get(w, 0) + rng.randint(1, 50)
    return d


def write(p: Path, d: dict, factor: int = 1):
    p.write_text("".join(f"{w} {c * factor}\n" for w, c in d.items()), encoding="utf-8")


def original(train, dev, out: Path, variant, merges, glob, minf):
    fi = [open(p, encoding="utf-8") for p in train]
    fd = [open(p, encoding="utf-8") for p in dev]
    with open(out, "w", encoding="utf-8") as o, contextlib.redirect_stderr(io.StringIO()):
        if variant == "base":
            P.learn_bpe(fi, o, fd, merges, min_frequency=minf, is_dict=True, num_global=glob)
        else:
            P.learn_bpe_moving_window(fi, o, fd, merges, window_size=20, alpha=2, min_frequency=minf, is_dict=True,
                                      num_global=glob)
    for f in fi + fd:
        f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/pafast")
    ap.add_argument("--seeds", type=int, default=40)
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="pafast-original-"))
    bad = 0
    for seed in range(a.seeds):
        rng = random.Random(seed)
        n_langs = rng.randint(1, 5)
        shared = "abcde"
        tr, dv, raw = [], [], []
        for l in range(n_langs):
            alpha = shared + "".join(chr(0x400 + 40 * l + k) for k in range(rng.randint(1, 4)))
            for kind, n, lst in (("tr", 400, tr), ("dv", 60, dv)):
                d = corpus(rng, alpha, n)
                p = work / f"{seed}_{kind}{l}"
                write(p, d)
                lst.append(p)
                if kind == "tr":
                    raw.append(d)
        variant = rng.choice(["base", "window"])
        glob = rng.choice([0, 0, 5, 20])
        merges = rng.choice([50, 200, 600])
        minf = rng.choice([2, 2, 3])
        par = rng.choice(["3", "20000"])
        weighted = n_langs > 1 and rng.random() < 0.3
        ref_train = tr
        if weighted:  # the original on doubled counts of language 0 = pafast with --train-weight 2 for it
            ref_train = [work / f"{seed}_tr0x2"] + tr[1:]
            write(ref_train[0], raw[0], 2)
        ref = work / f"{seed}_ref"
        original(ref_train, dv, ref, variant, merges, glob, minf)
        mine = work / f"{seed}_mine"
        cmd = [a.bin, "learn", "--train", *map(str, tr), "--dev", *map(str, dv), "--out", str(mine),
               "--merges", str(merges), "--variant", variant, "--global-merges", str(glob), "--window-size", "20",
               "--alpha", "2", "--min-frequency", str(minf), "--log-every", "0", "--parallel-threshold", par]
        if weighted:
            cmd += ["--train-weight", "2", *(["1"] * (n_langs - 1))]
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        x, y = ref.read_text(encoding="utf-8").splitlines(), mine.read_text(encoding="utf-8").splitlines()
        k = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
        ok = x == y
        bad += not ok
        print(f"seed {seed}: {n_langs} languages, {variant}, global {glob}, min frequency {minf}, "
              f"{'weight 2, ' if weighted else ''}parallel threshold {par}: {len(y) - 1} merges "
              + ("same" if ok else f"DIFF at line {k}: {x[k] if k is not None else ''} | {y[k] if k is not None else ''}"))
    print(f"{bad} of {a.seeds} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
