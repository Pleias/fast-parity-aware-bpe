"""Random multilingual text for the checks: several scripts, Zipf-distributed words, numbers, punctuation, line
breaks and paragraphs. Deterministic for a seed."""

import json
import random
import unicodedata
from pathlib import Path

SCRIPTS = {
    "latin": "abcdefghijklmnoprstuvwyzéèàüöçñ",
    "cyrillic": "абвгдежзиклмнопрстуфхцчшщыэюя",
    "greek": "αβγδεζηθικλμνξοπρστυφχψωάέή",
    "devanagari": "कखगघचछजझटठडढणतथदधनपफबभमयरलवशसह" + "ािीुूेैोौं",
    "han": "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年",
    "arabic": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
    "latin_marks": "aeiounst" + "́̀̈",  # combining marks: NFC composes some of them
}
PUNCT = [".", ",", "!", "?", ";", ":", "-", "(", ")", "\"", "...", "%", "/"]


def language(rng: random.Random, script: str, n_words: int) -> list[str]:
    letters = SCRIPTS[script]
    words = set()
    while len(words) < n_words:
        w = "".join(rng.choice(letters) for _ in range(rng.randint(1, 9)))
        if script == "latin_marks" and unicodedata.category(w[0]) == "Mn":
            continue
        words.add(w)
    return sorted(words)


def text(rng: random.Random, vocab: list[str], n_bytes: int, sep: str = " ") -> str:
    weights = [1.0 / (r + 1) ** 1.1 for r in range(len(vocab))]
    out, size = [], 0
    while size < n_bytes:
        sent = rng.choices(vocab, weights, k=rng.randint(3, 18))
        if rng.random() < 0.2:
            sent.insert(rng.randrange(len(sent)), str(rng.randint(0, 10 ** rng.randint(1, 7))))
        if sent and rng.random() < 0.15:
            sent[0] = sent[0].capitalize()
        s = sep.join(sent)
        if rng.random() < 0.3:
            s += rng.choice(PUNCT)
        s += rng.choice([" ", " ", "\n", "\n\n", "  ", "\t", "\n "])
        out.append(s)
        size += len(s.encode("utf-8"))
    return "".join(out)


def make(root: Path, seed: int, n_langs: int, train_bytes: int, dev_bytes: int, jsonl_share: float = 0.3):
    """Write train and dev files for `n_langs` languages; returns (names, train paths, dev paths)."""
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    scripts = rng.sample(sorted(SCRIPTS), n_langs)
    names, train, dev = [], [], []
    for i, s in enumerate(scripts):
        vocab = language(rng, s, rng.choice([200, 800, 3000]))
        sep = "" if s == "han" and rng.random() < 0.5 else " "
        name = f"l{i}_{s}"
        jsonl = rng.random() < jsonl_share
        for kind, n, lst in (("train", train_bytes, train), ("dev", dev_bytes, dev)):
            t = text(rng, vocab, n, sep)
            if jsonl:
                p = root / f"{name}.{kind}.jsonl"
                docs, a = [], 0
                while a < len(t):
                    b = min(len(t), a + rng.randint(200, 3000))
                    docs.append(t[a:b])
                    a = b
                p.write_text("".join(json.dumps({"text": d, "id": k % 17}, ensure_ascii=False) + "\n"
                                     for k, d in enumerate(docs)), encoding="utf-8")
            else:
                p = root / f"{name}.{kind}.txt"
                p.write_text(t, encoding="utf-8")
            lst.append(p)
        names.append(name)
    return names, train, dev


def documents(path: Path) -> list[str]:
    """The texts of a file as the trainer sees them: the whole file for .txt, one text per line for .jsonl."""
    if path.suffix == ".jsonl":
        return [json.loads(x)["text"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [path.read_text(encoding="utf-8")]
