"""Is every line on the demo page coloured the way the dictionary says?   python tests/check_demo.py [net.npz]"""
import re
import sys
from html import unescape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
from reference import LABELS, Net, highlight  # noqa: E402

net = Net(sys.argv[1]) if len(sys.argv) > 1 else Net()
page = (ROOT / "demo/index.html").read_text(encoding="utf-8")
blocks = re.findall(r'<p class="slant[^"]*">(.*?)</p>', page) + re.findall(r":`(.*?)`", page, re.S)
lines = [unescape(l) for b in blocks if "$" not in b for l in re.split(r"<br>|\n", b)]
lines += re.findall(r"(\w+):'#", page)  # the colour key

z = np.load(ROOT / "data/words.npz")
wanted = {w: [LABELS[k] for k in row[:len(w)]] for w, row in zip(z["words"].tolist(), z["y"])}
key = lambda word: word.lower().replace("\u2019", "'")
strange, wrong = {}, 0


def truth(word):
    if key(word) in wanted:
        return wanted[key(word)]
    strange[word] = " ".join(l for l in net.read(word) if l not in "O+")
    return net.read(word)


for line in dict.fromkeys(lines):
    got, want = highlight(line, net.read), highlight(line, truth)
    if got != want:
        wrong += 1
        words = [w for w in re.findall(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*", line) if net.read(w) != truth(w)]
        print(f"  {line!r}: " + ", ".join(f"{w} read as {' '.join(l for l in net.read(w) if l not in 'O+')}, "
                                          f"should be {' '.join(l for l in truth(w) if l not in 'O+')}" for w in words))
print(f"{len(dict.fromkeys(lines)) - wrong} of {len(dict.fromkeys(lines))} lines are right")
print("not in the dictionary:", "; ".join(f"{w} -> {l}" for w, l in strange.items()))
