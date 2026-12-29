"""Random lines of text and what the font should make of them, shared by the two checks."""
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
from reference import LETTERS, UNDER, highlight  # noqa: E402

ODDITIES = ["caf\u00e9", "don\u2019t", "24", "\u2014", "a-b", "\u201cyo\u201d", "x2", "R.E.M."]


def random_lines(count: int, longest: int = 12, seed: int = 4) -> list[str]:
    """Mostly everyday words, some rare ones, some keyboard mashing, with capitals and punctuation."""
    rng = random.Random(seed)
    z = np.load(ROOT / "data/words.npz")
    known, odds = z["words"].tolist(), (z["freq"] + 1e-6) ** 0.6
    often = rng.choices(known, weights=odds, k=count * 8)
    out = []
    for _ in range(count):
        words = []
        for _ in range(rng.randint(1, longest)):
            r = rng.random()
            w = (rng.choice(often) if r < 0.7 else rng.choice(known) if r < 0.85 else
                 "".join(rng.choices(LETTERS, k=rng.randint(1, 16))) if r < 0.97 else rng.choice(ODDITIES))
            words.append(w.upper() if rng.random() < 0.05 else w.capitalize() if rng.random() < 0.15 else w)
        out.append("".join(w + rng.choice([" ", " ", " ", " ", ", ", ". ", "! ", "-"]) for w in words).strip())
    return out


def expected(text: str, net, char_map: dict[int, str], rhymes_only=False) -> list[str]:
    """The name of the glyph that should be visible for every character."""
    return [char_map[ord(c)] + ("" if mark is None or rhymes_only and mark[0] == UNDER else ".{}{}{}".format(mark[0], mark[2], mark[1]))
            for c, mark in zip(text, highlight(text, net.read))]
