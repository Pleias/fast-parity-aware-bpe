"""Benchmark text: the first documents of one FineWeb-2 shard per language (public, ODC-By), read with HTTP range
requests (no full download), plus FLORES+ dev as the dev text. Run from the repository root:

    uv run --group bench python scripts/bench_data.py --mb-per-language 12.5 --out bench/data \
        [--flores-dir DIR]

Writes <out>/<lang>.train.jsonl (documents in order, until the size) and <out>/<lang>.dev.jsonl. FLORES+ dev comes from
--flores-dir (<lang>.jsonl files with a "text" field), or else from the gated dataset openlanguagedata/flores_plus
(accept its terms on the Hugging Face Hub and log in first).
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download, list_repo_files

# language: (FineWeb-2 subset, FLORES+ code)
LANGS = {
    "de": ("deu_Latn", "deu_Latn"),
    "fr": ("fra_Latn", "fra_Latn"),
    "es": ("spa_Latn", "spa_Latn"),
    "ru": ("rus_Cyrl", "rus_Cyrl"),
    "el": ("ell_Grek", "ell_Grek"),
    "hi": ("hin_Deva", "hin_Deva"),
    "ar": ("arb_Arab", "arb_Arab"),
    "zh": ("cmn_Hani", "cmn_Hani"),
}


def fineweb(lang: str, subset: str, budget: int, out: Path):
    fs = HfFileSystem()
    files = sorted(f for f in list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
                   if f.startswith(f"data/{subset}/train/") and f.endswith(".parquet"))
    n = docs = 0
    with open(out, "w", encoding="utf-8") as o:
        for fn in files:
            with fs.open(f"datasets/HuggingFaceFW/fineweb-2/{fn}", "rb") as fh:
                for b in pq.ParquetFile(fh).iter_batches(columns=["text"], batch_size=512):
                    for t in b.column(0).to_pylist():
                        if not t:
                            continue
                        o.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                        n += len(t.encode("utf-8"))
                        docs += 1
                        if n >= budget:
                            return n, docs, fn
    return n, docs, files[-1]


def flores(lang: str, code: str, flores_dir: str, out: Path):
    if flores_dir:
        src = Path(flores_dir) / f"{lang}.jsonl"
        texts = [json.loads(x)["text"] for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        p = hf_hub_download("openlanguagedata/flores_plus", f"dev/{code}.parquet", repo_type="dataset")
        texts = pq.read_table(p, columns=["text"]).column(0).to_pylist()
    out.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")
    return len(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb-per-language", type=float, default=12.5)
    ap.add_argument("--out", default="bench/data")
    ap.add_argument("--flores-dir", default="")
    ap.add_argument("--langs", default=",".join(LANGS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for lang in a.langs.split(","):
        subset, code = LANGS[lang]
        n, docs, fn = fineweb(lang, subset, int(a.mb_per_language * 1e6), out / f"{lang}.train.jsonl")
        k = flores(lang, code, a.flores_dir, out / f"{lang}.dev.jsonl")
        manifest[lang] = {"fineweb2_file": fn, "train_bytes": n, "train_docs": docs, "dev_sentences": k}
        print(lang, manifest[lang], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
