<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pleias-logo-dark.png">
    <img src="assets/pleias-logo.png" alt="Pleias" width="320">
  </picture>
</p>

# Fast parity-aware BPE

A fast trainer for **parity-aware BPE** tokenizers, written in Rust. It reads text in several languages and writes a
Hugging Face `tokenizer.json` that loads in `tokenizers` and `transformers`.

Pleias used it to learn the merges of the [Baguettotron 2.0 tokenizer](https://huggingface.co/PleIAs/baguettotron-2.0-tokenizer).
How and why: [the blog post](https://pleias.ai/blog/tokeniser).

## Why

A tokenizer trained with plain BPE on multilingual text gives most of its merges to the languages with the most text.
The other languages then need many more tokens for the same content, which makes them slower and more expensive to
train on and to use.

[Parity-aware BPE](https://aclanthology.org/2026.acl-long.342/) (Foroutan et al., ACL 2026) changes one step of BPE:
at each merge, the language whose dev text currently has the most tokens chooses the pair to merge. The dev text is
parallel (the same sentences in every language), so the token cost per language becomes more equal.

The original Python code is slow on real data: 11.8 hours for 131k merges on 500 MB of text. This trainer learns the
same merges in seconds to minutes (see [Speed](#speed)).

## Install

You need Rust 1.85 or newer ([rustup.rs](https://rustup.rs)).

```sh
git clone https://github.com/Pleias/fast-parity-aware-bpe
cd fast-parity-aware-bpe
cargo build --release          # the binary is target/release/pafast
# or: cargo install --path .   # puts pafast on your PATH
```

## Quickstart

One training file per language (`.txt`, or `.jsonl` with a `"text"` field), and one dev file per language in the same
order. The dev files should be parallel, for example [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus)
dev.

```sh
pafast train \
  --train en.jsonl fr.jsonl hi.jsonl zh.jsonl \
  --dev   en.dev.txt fr.dev.txt hi.dev.txt zh.dev.txt \
  --vocab-size 65536 --special-tokens "<|endoftext|>" \
  --out my-tokenizer/
```

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("my-tokenizer/")
ids = tok("Parity-aware BPE, en français aussi.")["input_ids"]
print(tok.decode(ids))
```

`tokenizers.Tokenizer.from_file("my-tokenizer/tokenizer.json")` works as well. The output folder also has
`merges.txt`, `trace.tsv` (which language chose each merge) and `train_info.json` (settings, sizes, times).

## Main options

`pafast train --help` lists all options. The default text pipeline is the one of Pleias' Baguettotron tokenizer
experiments. The released Baguettotron 2.0 tokenizer used `--vocab-size 131072 --global-merges 65536`, a training weight
of 2 for English, and source-aware counts (`--source-field`, `--beta 0.75`). Its split pattern is longer than the
default (it also handles LaTeX commands and decimal numbers): copy it from its `tokenizer.json` into `--split-regex`.
Its 2,000 super-tokens come from a second step that is not in this trainer.

| Option | Default | What it does |
| --- | --- | --- |
| `--vocab-size N` | 65536 | Vocabulary size, with the 256 byte symbols and the special tokens. |
| `--global-merges N` | 0 | The first N merges are plain BPE on all languages together, then parity-aware merges (a hybrid). |
| `--variant base\|window` | base | `base` is the paper's rule. `window` skips a language that chose more than `alpha / languages` of the last `--window-size` merges. |
| `--bpe` | off | Plain BPE on all languages together (no dev text needed). |
| `--train-weight W...` | 1 each | Integer weight per language: 2 counts its training text twice. |
| `--min-frequency N` | 2 | Stop when the best pair of the choosing language occurs fewer than N times. |
| `--no-whole-chars` | off | By default a merge gives whole UTF-8 characters (or the start of one), so a token never joins part of a character to other text. This turns that rule off. The original code and HF tokenizers do not have the rule. |
| `--source-field F` | none | For `.jsonl`: the field that names each document's source (site, repository, book). A pair's score becomes the sum over sources of `count^beta` (`--beta`, default 0.75), so a pair must be frequent in many sources, not in one large one. |
| `--special-tokens T...` | none | Special tokens get ids 0, 1, ... |
| `--threads N` | all cores | Threads for counting and merging. Merges are the same for every thread count. |

The text pipeline is NFC normalization, then a split into words, then GPT-2 byte-level symbols. The default split
(`--pre-tokenizer script`) keeps the letters of one script together, puts numbers in groups of three digits (from the
right) and keeps line breaks apart. To change it:

* `--normalizer nfkc` or `none`
* `--pre-tokenizer gpt2` for the GPT-2 regex of Hugging Face `ByteLevel`
* `--digits 1` for one digit per token
* `--split-regex REGEX` for your own split (Oniguruma syntax, Hugging Face `Split` with `isolated` behavior)

The same pipeline is written into `tokenizer.json`, so the tokenizer splits text at inference exactly as during
training.

### Step by step

`pafast train` does three steps that you can also run separately, for example to count large data once and train
several tokenizers from the counts:

```sh
pafast count en.jsonl fr.jsonl --out-dir counts/            # word counts: counts/en.counts.txt, ...
pafast count dev/en.txt dev/fr.txt --out-dir counts/dev/    # counts/dev/en.counts.txt, ...
pafast learn --train counts/en.counts.txt counts/fr.counts.txt \
             --dev counts/dev/en.counts.txt counts/dev/fr.counts.txt \
             --merges 64000 --whole-chars --out merges.txt   # merges from word counts
pafast export --merges merges.txt --out my-tokenizer/        # tokenizer.json from merges
```

`pafast learn` keeps the interface of the first version of this trainer (note that `--whole-chars` is off by default
there). As a Rust library, the crate exposes the trainer (`fast_parity_aware_bpe::train`); use
`default-features = false` to leave out the command line and the Hugging Face dependencies.

## How it works

1. **Count.** Each file is normalized, split into words and converted to byte-level symbols, in parallel. Training
   only sees the distinct words and their counts per language.
2. **Choose.** The dev text is kept as words too, so the number of dev tokens per language is known after every merge.
   The language with the most dev tokens chooses (or every language together for global merges).
3. **Find the best pair.** Pair counts are kept per language (and for all languages together, for global merges)
   in 64 hash shards, each with a max-heap. When a pair's count goes down, its old heap entry stays; it is checked
   against the true count when it reaches the top. Ties go to the pair with the larger strings, as in the original
   code.
4. **Merge.** Each pair keeps a list of the words where it occurs, so a merge only visits those words. Large merges
   are split across threads. The pair counts of all languages and the dev token counts are updated from the changes.

Words are stored in one flat array of symbol ids, and pair counts in 64 hash shards. This keeps memory low: in the
first benchmark below, 22.6 GB against 126 GB for HF tokenizers.

## Correctness

The tests check that this trainer learns exactly the same merges, in the same order, as other implementations:

* **HF tokenizers 0.23.3 `ParityBpeTrainer`**: same merges from the same raw text, for the base variant with and
  without global merges and the window variant without them, on random multilingual text (`tests/compare_hf.py`), and
  on the benchmark data below (65,280 merges).
* **The original Python code** ([swiss-ai/parity-aware-bpe](https://github.com/swiss-ai/parity-aware-bpe)): same
  merges on random word counts, base and window variants, global merges, weights (`tests/compare_original.py`).
* **A naive reference** that recounts every pair at every step: same merges with whole characters, weights,
  source-aware scores, all variants, several thread counts and with the parallel merge forced on (`tests/reference.rs`).
* **Plain BPE**: with one language, or with `--bpe`, the merges equal HF `ParityBpeTrainer`. HF `BpeTrainer` breaks
  ties between pairs with the same count in another way; up to the first tie the merges are the same.
* The written `tokenizer.json` loads in `tokenizers` and `transformers`, and decodes back to the (NFC) input.

Known differences with HF `ParityBpeTrainer`, where this trainer follows the original code:

* When the choosing language has no pair left above `--min-frequency`, training stops. HF marks that language as done
  and goes on with the others.
* Window variant with global merges: the share is `alpha / (languages + 1)`; HF uses `alpha / languages`.
* HF has no whole-characters rule and no source-aware scores; compare with `--no-whole-chars`.

Run the tests:

```sh
cargo test                                                        # Rust tests
cargo build --release
uv run python tests/compare_hf.py                                 # against HF tokenizers
uv run --group original python tests/compare_original.py          # against the original Python code
```

## Speed

**One CPU node** (2 x Xeon Gold 6248, 40 threads), from word counts. These numbers are from the first version of this
trainer (commit b6d9a39 of the Baguettotron tokenizer repository).

![Time to learn 131,000 parity-aware merges on 5 GB of Wikipedia text in 38 languages (log scale)](assets/speed.png)

On 5 GB of Wikipedia text in 38 languages, 131,000 merges: the original Python code needs 32.4 h (1 thread), HF
tokenizers 46 min and this trainer 110 s. On the training text of Baguettotron 2.0 (5.3 GB, 133,317 merges):

| Trainer | Time | Peak memory |
| --- | --- | --- |
| HF tokenizers 0.23.3 `ParityBpeTrainer` | 51 min | 126 GB |
| fast parity-aware BPE | 135 s | 22.6 GB |

**Laptop** (Apple M5, 10 cores, 24 GB, on battery; this release). 101 MB of text in 8 languages (de, fr, es, ru, el,
hi, ar, zh: the first 12.5 MB of one FineWeb-2 shard each), FLORES+ dev as dev text, vocabulary 65,536 (65,280
merges), base variant, minimum frequency 2. The times include reading and pre-tokenizing the text. Both trainers learn
the same 65,280 merges.

| Trainer | Threads | Time | Peak memory (RSS) |
| --- | --- | --- | --- |
| HF tokenizers 0.23.3 `ParityBpeTrainer` | 10 | 241 s | 3.6 GB |
| fast parity-aware BPE, `--no-whole-chars` | 10 | 6.6 s | 1.3 GB |
| fast parity-aware BPE, `--no-whole-chars` | 1 | 14.2 s | 1.3 GB |
| fast parity-aware BPE, defaults (whole characters) | 10 | 6.2 s | 1.7 GB |

`scripts/bench_data.py` downloads the benchmark text and `scripts/bench.py` runs the comparison.

## Credits

* Pavel Chizhov ([@pchizhov](https://github.com/pchizhov)) wrote the initial Rust code and added source-aware counts.
* Ilia Badanin ([@nov3o](https://github.com/nov3o)) did the performance optimizations.
* Pieter Delobelle ([@iPieter](https://github.com/iPieter)) added the whole-characters rule, training weights, the
  text-to-tokenizer pipeline, performance comparisons and the tests.

## Citation

If you use this trainer, please cite it (GitHub also shows this citation from [CITATION.cff](CITATION.cff)):

```bibtex
@software{chizhov-etal-2026-fast-parity-aware-bpe,
    title = "Fast parity-aware {BPE}",
    author = "Chizhov, Pavel and Badanin, Ilia and Delobelle, Pieter",
    organization = "Pleias",
    year = "2026",
    version = "0.1.0",
    url = "https://github.com/Pleias/fast-parity-aware-bpe"
}
```

The algorithm is from Foroutan et al. (2026). Please also cite their paper:

```bibtex
@inproceedings{foroutan-etal-2026-parity,
    title = "Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization",
    author = "Foroutan, Negar and Meister, Clara and Paul, Debjit and Niklaus, Joel and Ahmadi, Sina and
      Bosselut, Antoine and Sennrich, Rico",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.342/",
    doi = "10.18653/v1/2026.acl-long.342",
    pages = "7514--7538"
}
```

## Licence

Apache-2.0. See [LICENSE](LICENSE).

The original code of parity-aware BPE ([swiss-ai/parity-aware-bpe](https://github.com/swiss-ai/parity-aware-bpe)) has
the MIT licence. This repository does not contain its code: the trainer is a new implementation, and
`tests/compare_original.py` installs the original code only to compare the merges.
