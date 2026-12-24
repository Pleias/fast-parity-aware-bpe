"""Time and peak memory of `pafast train` and of HF tokenizers' ParityBpeTrainer on the same text, with the same
pipeline and settings, and a check that both learn the same merges. Run from the repository root after
`cargo build --release` and scripts/bench_data.py:

    uv run python scripts/bench.py --data bench/data --out bench/runs --vocab-size 65536 --threads 10

Each run is its own process under /usr/bin/time -l (macOS) or /usr/bin/time -v (Linux), which gives the wall time and
the peak resident memory. On a laptop, keep it awake and on power (macOS: `caffeinate -dims uv run ...`): a run during
sleep gives a wrong wall time. Both trainers start from the raw text: the time includes reading and pre-tokenizing it.
HF ParityBpeTrainer has no whole-characters rule, so the comparison runs pafast with --no-whole-chars; a last run gives
the time of pafast with its defaults (whole characters on).
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path


def documents(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def hf_train(a):
    """Train with HF ParityBpeTrainer (runs in its own process, under /usr/bin/time)."""
    from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import BPE
    from tokenizers.trainers import ParityBpeTrainer

    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    pts = spec["pre_tokenizer"]["pretokenizers"]
    tok = Tokenizer(BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pts[0]["pattern"]["Regex"]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = ParityBpeTrainer(num_merges=a.num_merges, variant="base", min_frequency=2,
                               global_merges=a.global_merges, show_progress=False)
    langs = a.langs.split(",")
    data = Path(a.data)
    t0 = time.time()
    trainer.train_from_iterator(tok, train_iterators=[documents(data / f"{l}.train.jsonl") for l in langs],
                                dev_iterators=[documents(data / f"{l}.dev.jsonl") for l in langs])
    seconds = time.time() - t0
    tok.save(str(Path(a.out) / "tokenizer.json"))
    (Path(a.out) / "hf_info.json").write_text(json.dumps({"seconds_train_from_iterator": seconds}) + "\n")


def timed(cmd, env, log: Path):
    """Run cmd under /usr/bin/time; return (wall seconds, peak resident MB)."""
    mac = platform.system() == "Darwin"
    full = ["/usr/bin/time", "-l" if mac else "-v", *cmd]
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(full, env=env, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    text = log.read_text(errors="replace")
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{text[-2000:]}")
    if mac:
        rss = int(re.search(r"(\d+)\s+maximum resident set size", text).group(1)) / 1e6
    else:
        rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text).group(1)) / 1e3
    return wall, rss


def merges(path: Path):
    return [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m)
            for m in json.loads(path.read_text(encoding="utf-8"))["model"]["merges"]]


def hardware():
    if platform.system() == "Darwin":
        q = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        p, e = q("hw.perflevel0.physicalcpu"), q("hw.perflevel1.physicalcpu")
        power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.split("'")
        return (f"{q('machdep.cpu.brand_string')}, {q('hw.ncpu')} cores ({p} performance + {e} efficiency), "
                f"{int(q('hw.memsize')) / 2**30:.0f} GB, macOS {platform.mac_ver()[0]}"
                + (f", on {power[1]}" if len(power) > 1 else ""))
    return f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, {platform.platform()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bench/data")
    ap.add_argument("--out", default="bench/runs")
    ap.add_argument("--langs", default="de,fr,es,ru,el,hi,ar,zh")
    ap.add_argument("--vocab-size", type=int, default=65536)
    ap.add_argument("--global-merges", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--pafast", default="target/release/pafast")
    ap.add_argument("--skip-hf", action="store_true")
    # internal: the HF run
    ap.add_argument("--hf", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    ap.add_argument("--num-merges", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.hf:
        return hf_train(a)

    import tokenizers

    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    langs = a.langs.split(",")
    train = [str(data / f"{l}.train.jsonl") for l in langs]
    dev = [str(data / f"{l}.dev.jsonl") for l in langs]
    env = dict(os.environ, RAYON_NUM_THREADS=str(a.threads))
    version = subprocess.run([a.pafast, "--version"], capture_output=True, text=True).stdout.strip()
    res = {
        "hardware": hardware(),
        "threads": a.threads,
        "data": {"languages": langs, "train_bytes": sum(os.path.getsize(p) for p in train),
                 "dev_bytes": sum(os.path.getsize(p) for p in dev)},
        "settings": {"vocab_size": a.vocab_size, "global_merges": a.global_merges, "variant": "base",
                     "min_frequency": 2, "pipeline": "NFC, script split (digits in groups of 3), byte-level"},
        "versions": {"pafast": version, "tokenizers": tokenizers.__version__},
        "runs": {},
    }
    common = ["--train", *train, "--dev", *dev, "--vocab-size", str(a.vocab_size), "--global-merges",
              str(a.global_merges), "--threads", str(a.threads), "--quiet"]

    o = out / "pafast_no_whole_chars"
    wall, rss = timed([a.pafast, "train", *common, "--no-whole-chars", "--out", str(o)], env, out / "pafast.time.txt")
    info = json.loads((o / "train_info.json").read_text())
    ours = merges(o / "tokenizer.json")
    res["runs"]["pafast --no-whole-chars"] = {"wall_s": round(wall, 1), "peak_rss_mb": round(rss),
                                              "merges": len(ours), "seconds": info["seconds"]}
    print("pafast --no-whole-chars", res["runs"]["pafast --no-whole-chars"], flush=True)

    if not a.skip_hf:
        h = out / "hf"
        h.mkdir(exist_ok=True)
        cmd = [sys.executable, __file__, "--hf", "--spec", str(o / "tokenizer.json"), "--num-merges", str(len(ours)),
               "--global-merges", str(a.global_merges), "--data", str(data), "--langs", a.langs, "--out", str(h)]
        wall, rss = timed(cmd, env, out / "hf.time.txt")
        theirs = merges(h / "tokenizer.json")
        k = next((i for i, (x, y) in enumerate(zip(ours, theirs)) if x != y), None)
        same = ours == theirs
        res["runs"]["HF ParityBpeTrainer"] = {
            "wall_s": round(wall, 1), "peak_rss_mb": round(rss), "merges": len(theirs),
            "seconds_train_from_iterator": round(json.loads((h / "hf_info.json").read_text())
                                                 ["seconds_train_from_iterator"], 1),
            "same_merges_as_pafast": same, "first_difference": k}
        print("HF ParityBpeTrainer", res["runs"]["HF ParityBpeTrainer"], flush=True)

    o = out / "pafast_default"
    wall, rss = timed([a.pafast, "train", *common, "--out", str(o)], env, out / "pafast_default.time.txt")
    info = json.loads((o / "train_info.json").read_text())
    res["runs"]["pafast (whole characters)"] = {"wall_s": round(wall, 1), "peak_rss_mb": round(rss),
                                                "merges": len(merges(o / "tokenizer.json")), "seconds": info["seconds"]}
    print("pafast (whole characters)", res["runs"]["pafast (whole characters)"], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
