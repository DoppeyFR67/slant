"""Scores the net that is in the font on every word of the dictionary.   python tests/check_accuracy.py [net.npz]

Reads the words with the plain Python version, the one that check_font.py compares the font with, and makes sure
that the fast version used in training reads all of them the same way. Needs torch.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "compiler")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from common import LABELS, PAD, load, score  # noqa: E402
from reference import Net  # noqa: E402
from student import run_tables  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/net.npz"
net, z, d, number = Net(path), np.load(path), load(), {label: i for i, label in enumerate(LABELS)}
x, y, freq, split = (d[k] for k in ("x", "y", "freq", "split"))

plain = torch.zeros_like(x)
for i, word in enumerate(d["words"]):
    plain[i, :len(word)] = torch.tensor([number[label] for label in net.read(word)])
layers = range(sum(name.startswith("remember") for name in z.files))
tables = [tuple(torch.from_numpy(z[f"{kind}{i}"].astype(np.int64)) for kind in ("remember", "say")) for i in layers]
fast = run_tables(tables, x, bool(z["backwards"][0]))
same = ((plain == fast) | (x == PAD)).all(1)

print(f"{int(same.sum())} of {len(x)} words are read the same by both versions")
for name, words, weight in (("everyday text", freq > 0, freq), ("kept out of training", split == 2, None)):
    s = score(plain[words], y[words], None if weight is None else weight[words])
    print(f"{name}: right vowel {s['vowel']}%, right rhyme sound {s['rhyme']}%")
sys.exit(not bool(same.all()))
