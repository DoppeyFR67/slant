"""Opens the font in the real browsers and compares pixels.

Every line is drawn twice: once as plain text in Slant, and once with an answer font, where each coloured
letter has a code point of its own and no rules run. The two pictures must be identical.

    python tests/check_browsers.py [net.npz] [chrome edge firefox]
"""
import base64
import html
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from PIL import Image

from lines import ROOT, expected, random_lines
from build import build
from reference import Net

COLUMNS, ROWS, WIDE, HIGH = 3, 320, 480, 24
BROWSERS = {"chrome": r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "edge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "firefox": r"C:\Program Files\Mozilla Firefox\firefox.exe"}

args = sys.argv[1:]
net_path = Path(args.pop(0)) if args and args[0].endswith(".npz") else ROOT / "data/net.npz"
net, trial, answer = Net(net_path), ROOT / "build/browser.ttf", ROOT / "build/answer.ttf"
info = build(net, trial)

font = TTFont(trial)
del font["GSUB"]
painted = [f for f in info["order"] if "." in f and f.startswith("u") or f in info["char_map"].values()]
point = {name: 0xF0000 + i for i, name in enumerate(painted)}
table = CmapSubtable.newSubtable(12)
table.platformID, table.platEncID, table.format, table.reserved, table.length, table.nGroups, table.language = 3, 10, 12, 0, 0, 0, 0
glyph_names = font.getGlyphOrder()
table.cmap = {code: glyph_names[info["gid"][name]] for name, code in point.items()}
font["cmap"] = newTable("cmap"); font["cmap"].tableVersion, font["cmap"].tables = 0, [table]
font.save(answer)

lines = random_lines(COLUMNS * ROWS, longest=9, seed=11)
face = lambda name, path: (f"@font-face{{font-family:{name};src:url(data:font/ttf;base64,"
                           f"{base64.b64encode(path.read_bytes()).decode()})}}")
cells = []
for i, text in enumerate(lines):
    x, y = i % COLUMNS * WIDE, i // COLUMNS * 2 * HIGH
    key = "".join(f"&#{point[name]};" for name in expected(text, net, info["char_map"]))
    cells += [f'<p class=a style="left:{x}px;top:{y}px">{html.escape(text)}</p>', f'<p class=b style="left:{x}px;top:{y + HIGH}px">{key}</p>']
page = ROOT / "build/browser.html"
page.write_text(f"""<!DOCTYPE html><meta charset=utf-8><style>{face("Slant", trial)}{face("Answer", answer)}
body{{margin:0;height:{2 * ROWS * HIGH}px}}p{{position:absolute;margin:0;width:{WIDE - 10}px;height:{HIGH}px;overflow:hidden;white-space:pre;
font:15px/{HIGH}px Slant}}.b{{font-family:Answer}}</style>{"".join(cells)}""", encoding="utf-8")


def look(name: str) -> str:
    size, shot = (COLUMNS * WIDE, 2 * ROWS * HIGH), ROOT / f"build/browser_{name}.png"
    shot.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        flags = (["--headless", "--no-remote", "--profile", profile, "--window-size", f"{size[0]},{size[1]}", "--screenshot", str(shot)]
                 if name == "firefox" else
                 ["--headless=new", f"--user-data-dir={profile}", "--no-first-run", "--disable-extensions", "--hide-scrollbars",
                  "--force-device-scale-factor=1", f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=20000", f"--screenshot={shot}"])
        subprocess.run([BROWSERS[name], *flags, page.as_uri()], timeout=150, capture_output=True)
    picture = np.asarray(Image.open(shot).convert("RGB")).astype(int)
    same, colourful, first = 0, 0, None
    for i, text in enumerate(lines):
        x, y = i % COLUMNS * WIDE, i // COLUMNS * 2 * HIGH
        a, b = picture[y:y + HIGH, x:x + WIDE], picture[y + HIGH:y + 2 * HIGH, x:x + WIDE]
        same += (ok := a.shape == b.shape and a.size > 0 and (a == b).all())
        colourful += np.ptp(a, axis=2).max(initial=0) > 60
        first = first or (None if ok else text)
    return f"{name}: {same}/{len(lines)} lines identical, {colourful} of them with colour" + (f", first difference: {first!r}" if first else "")


with ThreadPoolExecutor() as pool:
    results = list(pool.map(look, args or BROWSERS))
print("\n".join(results))
sys.exit(any(f"{len(lines)}/{len(lines)}" not in r for r in results))
