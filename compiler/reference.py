"""What the font should do, written as ordinary Python. The tests hold the font to this, exactly."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "data/labels.json").read_text())
LETTERS, LABELS, VOWELS = META["letters"], META["labels"], META["vowels"]
KINDS = ["open"] + META["codas"]
ACCENTS = dict(zip("éèêáàâäíïóôöúüñç", "eeeaaaaiiooouunc")) | {"\u2019": "'"}
UNDER, HALF, FULL = 0, 1, 2


class Net:
    """The trained tables, two per layer: what to remember and what to say (see train/student.py)."""

    def __init__(self, path=ROOT / "data/net.npz"):
        z = np.load(path)
        self.layers = [(z[f"remember{i}"].tolist(), z[f"say{i}"].tolist(), bool(b)) for i, b in enumerate(z["backwards"])]
        self.order = [z[f"order{i}"].tolist() for i in range(len(self.layers))]  # reachable memories, most used first

    def read(self, word: str) -> list[str]:
        """One label per letter."""
        values = [LETTERS.index(ACCENTS.get(c, c).lower()) for c in word]
        for remember, say, backwards in self.layers:
            memory, out = len(remember) - 1, []
            for v in reversed(values) if backwards else values:
                memory = remember[memory][v]
                out.append(say[memory][v])
            values = out[::-1] if backwards else out
        return [LABELS[v] for v in values]


def is_letter(c: str) -> bool:
    return ACCENTS.get(c, c).lower() in LETTERS and c != " "


def highlight(text: str, read) -> list[tuple[int, str, str] | None]:
    """For each character: (level, vowel, shape), or None to leave it alone."""
    result: list = [None] * len(text)
    sounds = []  # [vowel, kind, weak, positions]
    for m in re.finditer("[^\0]+", "".join(c if is_letter(c) else "\0" for c in text)):
        labels = read(m[0])
        i = 0
        while i < len(labels):
            label = labels[i]
            if label.startswith("N_") and label[-1] != "0":
                end = i + 1
                while end < len(labels) and (labels[end] == "+" or labels[end].startswith("C_")):
                    end += 1
                closing = next((l[2:] for l in labels[i + 1:end] if l != "+"), "open")
                sounds.append([label[2:-1], closing, label[-1] == "w", range(m.start() + i, m.start() + end)])
                i = end
            else:
                i += 1
    if not sounds:
        return result
    last = sounds[-1]
    loud = [s for s in sounds if not s[2] or s is last]
    exact = [s for s in loud if s is last or any(o is not s and o[:2] == s[:2] for o in loud)]
    for s in loud:
        level = FULL if s in exact else HALF if any(o is not s and o[0] == s[0] for o in loud) else UNDER
        for n, at in enumerate(s[3]):
            shape = "single" if len(s[3]) == 1 else "start" if n == 0 else "end" if n == len(s[3]) - 1 else "mid"
            result[at] = (level, s[0], "flat" if level == UNDER else shape)
    return result
