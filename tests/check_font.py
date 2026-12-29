"""Shapes real text with HarfBuzz (the engine in Chrome, Edge, Firefox and Android) and compares every
letter with the plain-Python version of the same net. One mismatch is a failure.

    python tests/check_font.py [net.npz] [number of lines]
"""
import sys
import time
from pathlib import Path

import uharfbuzz as hb

from lines import ROOT, expected, random_lines
from build import build
from reference import Net

net_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "data/net.npz"
lines = random_lines(int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
net = Net(net_path)
out = ROOT / ("dist/Slant.ttf" if net_path == ROOT / "data/net.npz" else "build/trial.ttf")
t = time.perf_counter()
info = build(net, out)
print(f"built in {time.perf_counter() - t:.0f}s")

font = hb.Font(hb.Face(hb.Blob.from_file_path(str(out))))
order, cells = info["order"], info["cells"]


def shape(text, **features):
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, features)
    return buf


bad, example = 0, None
for n, text in enumerate(lines):
    quiet = n % 5 == 4  # every fifth line in "rhymes only" mode
    got = [order[i.codepoint] for i in shape(text, ss02=quiet).glyph_infos if i.codepoint not in cells]
    if got != (want := expected(text, net, info["char_map"], quiet)):
        bad += 1
        example = example or (text, [(a, b) for a, b in zip(got, want) if a != b][:4])
print(f"{len(lines) - bad}/{len(lines)} lines match the reference exactly")
if example:
    print("first mismatch:", example)

line = "neon on my sleeve and I believe in the scene that I weave now"
t = time.perf_counter()
for _ in range(100):
    shape(line)
print(f"  {(time.perf_counter() - t) * 10:.2f} ms for a {len(line)}-letter line")
widths = lambda b: sum(p.x_advance for p in b.glyph_positions)
xray = shape("through", ss01=True)
print("  x-ray mode turns", sum(order[i.codepoint].startswith("xray") for i in xray.glyph_infos), "hidden cells of 'through' into pictures and adds",
      widths(xray) - widths(shape("through")), "units of width")
sys.exit(bool(bad))
