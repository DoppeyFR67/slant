"""Builds the font: base typeface + trained net + the rules that turn sounds into colour.

    python compiler/build.py            -> dist/Slant.woff2, dist/Slant.ttf

Order of the rules inside the font:
    1. hide a cell in front of every letter
    2. the net: a few recurrent layers of trained tables, alternately reading right and left. It ends
       with one label per letter: which vowel starts here, or what kind of sound closes the syllable
    3. join each vowel with the sound that closes it
    4. compare syllables across the line: same vowel and ending = rhyme, same vowel = near miss
    5. stretch that verdict over all letters of the syllable and swap in the coloured glyphs

Two extra modes: ss01 shows the neurons above the letters, ss02 hides the underlines.
"""
from __future__ import annotations

import sys
from math import ceil, cos, log2, pi, radians, sin, tan
from pathlib import Path

import uharfbuzz as hb
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables.DefaultTable import DefaultTable
from fontTools.varLib import instancer

import otl
from fontnet import FontNet
from reference import ACCENTS, FULL, HALF, KINDS, LABELS, LETTERS, ROOT, UNDER, VOWELS, Net

FAMILY, VERSION = "Slant", "1.000"
BASE = ROOT / "vendor/archivo/archivo-latin-standard-normal.woff2"
AXES = {"wght": 760, "wdth": 88}
SHAPES = ["single", "start", "mid", "end"]
CHIP_BOTTOM, CHIP_TOP, ROUND = -225, 800, 150
LEVEL_TOP = {UNDER: -150, HALF: 40, FULL: CHIP_TOP}

# Mouth position as colour: open mouth = warm, closed = cool, tongue forward = green side, back = purple side.
COLOURS = {"IY": (.82, .135, 208), "IH": (.80, .150, 168), "EY": (.75, .190, 146), "EH": (.87, .190, 122),
           "AE": (.90, .175, 98), "AY": (.80, .165, 74), "AA": (.72, .185, 47), "AW": (.66, .210, 25),
           "AO": (.76, .150, 6), "OY": (.86, .080, 348), "OW": (.76, .190, 328), "UH": (.72, .150, 300),
           "UW": (.72, .150, 258), "AH": (.83, .060, 76), "ER": (.76, .045, 285)}
INK, XRAY = (0.08, 0.07, 0.06, 1), (0.55, 0.55, 0.58, 1)


def oklch(light, chroma, hue):
    """OKLCH to sRGB, giving up chroma until the colour fits on a screen."""
    while True:
        a, b = chroma * cos(radians(hue)), chroma * sin(radians(hue))
        l, m, s = ((light + 0.3963377774 * a + 0.2158037573 * b) ** 3, (light - 0.1055613458 * a - 0.0638541728 * b) ** 3,
                   (light - 0.0894841775 * a - 1.2914855480 * b) ** 3)
        rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
               -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s]
        if all(-0.001 <= c <= 1.001 for c in rgb):
            return tuple(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in (min(max(c, 0), 1) for c in rgb)) + (1,)
        chroma -= 0.002


class Glyphs:
    """Collects outlines, widths and colour layers in glyph order."""

    def __init__(self):
        self.order, self.outlines, self.widths, self.layers, self.gid = [], {}, {}, {}, {}

    def add(self, name, width, draw=None, layers=None) -> int:
        pen = TTGlyphPen(self.outlines)
        if draw:
            draw(pen)
        self.gid[name] = len(self.order)
        self.order.append(name)
        self.outlines[name], self.widths[name] = pen.glyph(), width
        if layers:
            self.layers[name] = layers
        return self.gid[name]

    def cells(self, prefix, count) -> list[int]:
        return [self.add(f"{prefix}.{i}", 0) for i in range(count)]


def box(pen, x0, y0, x1, y1, left=0, right=0, top=True, tongue=0):
    """Rectangle with rounded left and/or right corners (bottom ones only when top=False).

    The tongue reaches under the next letter's box to hide the seam. It is a bit slimmer than the box, so
    the edges don't get drawn twice there.
    """
    k = tan(pi / 8)

    def corner(cx, cy, r, start):
        if not r:
            return [((cx, cy), None)]
        pts = []
        for step in range(3):
            t = start - step * pi / 4
            pts.append(((cx + r * cos(t), cy + r * sin(t)), None if step == 0 else
                        (cx + r * cos(t) - r * k * sin(t), cy + r * sin(t) + r * k * cos(t))))
        return pts

    tl, tr = (left if top else 0), (right if top else 0)
    path = (corner(x0 + left, y0 + left, left, 3 * pi / 2) + corner(x0 + tl, y1 - tl, tl, pi) +
            corner(x1 - tr, y1 - tr, tr, pi / 2) +
            [((x1 + dx, y), None) for dx, y in ((0, y1 - 5), (tongue, y1 - 5), (tongue, y0 + 5), (0, y0 + 5)) if tongue] +
            corner(x1 - right, y0 + right, right, 0))
    r = lambda p: (round(p[0]), round(p[1]))
    pen.moveTo(r(path[0][0]))
    for point, control in path[1:]:
        pen.qCurveTo(r(control), r(point)) if control else pen.lineTo(r(point))
    pen.closePath()


def kerning(base_path, chars) -> dict[tuple[str, str], int]:
    """Reads the base typeface's kerning by asking a text shaper about every pair."""
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(base_path))))

    def width(text, kern):
        buf = hb.Buffer(); buf.add_str(text); buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": kern, "liga": False, "calt": False})
        return sum(p.x_advance for p in buf.glyph_positions)

    return {(a, b): k for a in chars for b in chars if (k := width(a + b, True) - width(a + b, False))}


def build(net: Net, out: Path):
    base = instancer.instantiateVariableFont(TTFont(BASE), AXES)
    plain = ROOT / "build/base.ttf"
    plain.parent.mkdir(exist_ok=True)
    base.flavor = None; base.save(plain)
    cmap, shapes = base.getBestCmap(), base.getGlyphSet()
    chars = [chr(c) for c in cmap if c < 0x17F or 0x2010 <= c <= 0x2044 or c in (0x20AC, 0x2122, 0x2212)]
    letters = [c for c in chars if ACCENTS.get(c, c).lower() in LETTERS]

    # ------------------------------------------------------------ what can be drawn
    g, char_map = Glyphs(), {}
    g.add(".notdef", 500, lambda p: box(p, 50, 0, 450, 686))
    for ch in chars:
        rec = DecomposingRecordingPen(shapes)
        shapes[cmap[ord(ch)]].draw(rec)
        g.add(f"u{ord(ch):04X}", shapes[cmap[ord(ch)]].width, rec.replay)
        char_map[ord(ch)] = f"u{ord(ch):04X}"
    painted: dict[tuple, dict[int, int]] = {}
    for ch in letters:
        letter = char_map[ord(ch)]
        w = g.widths[letter]
        for level in (UNDER, HALF, FULL):
            for shape in ["flat"] if level == UNDER else SHAPES:
                back = f"box{level}{shape}{w}"
                if back not in g.gid:
                    x0 = -8 if shape in ("single", "start") else 0
                    x1 = w + 8 if shape in ("single", "end") else w
                    r, tongue = min(ROUND, (w + 16) // 2), {"flat": 14, "start": 40, "mid": 40}.get(shape, 0)
                    g.add(back, w, lambda p: box(p, x0, CHIP_BOTTOM, x1, LEVEL_TOP[level], r if shape in ("single", "start") else 0,
                                                 r if shape in ("single", "end") else 0, level == FULL, tongue))
                for v, vowel in enumerate(VOWELS):
                    name = f"{letter}.{level}{shape}{vowel}"
                    painted.setdefault((level, vowel, shape), {})[g.gid[letter]] = g.add(
                        name, w, lambda p: p.addComponent(letter, (1, 0, 0, 1, 0, 0)),
                        [(back, v), (letter, len(VOWELS) if level == FULL else 0xFFFF)])
    drawn = len(g.order)

    # X-ray mode: every memory gets its own little dot pattern, one dot per neuron, one block per layer.
    pictures, floor = [], 880
    for i, (remember, _, _) in enumerate(net.layers):
        count, bits = len(remember) - 1, ceil(log2(len(remember) - 1))
        dots = [((b % 3) * 58, floor + (b // 3) * 58) for b in range(bits)]
        floor += ceil(bits / 3) * 58 + 40
        pictures.append([g.add(f"xray{i}.{k}", 0, lambda p: [box(p, 30 + x, y, 30 + x + 44, y + 44) for b, (x, y) in enumerate(dots)
                                                              if k >> b & 1]) for k in range(count)])
        for k in range(count):
            g.layers[f"xray{i}.{k}"] = [(f"xray{i}.{k}", len(VOWELS) + 1)]

    # ------------------------------------------------------------ 1-2: cells and the net
    first_cell = len(g.order)
    fn = FontNet()
    quiet, more = g.cells("quiet", 1)[0], g.cells("more", 1)[0]
    closing = dict(zip(KINDS[1:], g.cells("closing", len(KINDS) - 1)))
    vowel = {(v, s): g.add(f"vowel.{v}{s}", 0) for v in VOWELS for s in "1w"}
    meaning = {"O": quiet, "+": more} | {f"C_{k}": c for k, c in closing.items()} | {f"N_{v}{s}": c for (v, s), c in vowel.items()}

    symbols = g.cells("in", len(LETTERS))
    fn.add_cells({g.gid[char_map[ord(c)]]: symbols[LETTERS.index(ACCENTS.get(c, c).lower())] for c in letters})
    for i, (remember, say, backwards) in enumerate(net.layers):
        memory = g.cells(f"memory{i}", len(remember) - 1)
        spare = g.cells(f"spare{i}", len(symbols)) if backwards else ()
        answers = ([meaning.get(label, quiet) for label in LABELS] if i == len(net.layers) - 1 else
                   g.cells(f"symbol{i}", len(net.layers[i + 1][0][0])))
        fn.layer(symbols, memory, answers, remember, say, backwards, spare, net.order[i])
        fn.swap(dict(zip(memory, pictures[i])), "ss01")
        symbols = answers

    # Browsers may lay out text one word at a time unless a rule mentions the space. Rhymes need the whole
    # line, so here is a rule that turns a space into a space.
    fn.swap({g.gid[char_map[32]]: g.gid[char_map[32]]})

    # ------------------------------------------------------------ 3: syllables
    sound = {(v, s, k): g.add(f"sound.{v}{s}{k}", 0) for v in VOWELS for s in "1w" for k in KINDS}
    fn.scan_left([([closing[k]], {vowel[v, s]: sound[v, s, k] for v, s in vowel}) for k in closing],
                 {vowel[v, s]: sound[v, s, "open"] for v, s in vowel}, also=[quiet])

    # ------------------------------------------------------------ 4: rhymes
    rhyme = {(v, k): g.add(f"rhyme.{v}{k}", 0) for v in VOWELS for k in KINDS}
    near = {v: g.add(f"near.{v}", 0) for v in VOWELS}
    fn.last_on_line({sound[v, s, k]: rhyme[v, k] for v, s, k in sound}, among=sound.values())
    fn.swap({sound[v, "w", k]: quiet for v in VOWELS for k in KINDS})
    for v, k in rhyme:
        fn.partner({sound[v, "1", k]: rhyme[v, k]}, partners=[sound[v, "1", k], rhyme[v, k]])
    for v in VOWELS:
        ours = {sound[v, "1", k]: near[v] for k in KINDS}
        fn.partner(ours, partners=[*ours, near[v], *(rhyme[v, k] for k in KINDS)])

    # ------------------------------------------------------------ 5: colour
    head = {(l, v): g.add(f"head{l}.{v}", 0) for l in (UNDER, HALF, FULL) for v in VOWELS}
    tail = {(l, v): g.add(f"tail{l}.{v}", 0) for l in (UNDER, HALF, FULL) for v in VOWELS}
    final = {key: g.add("final.{}{}{}".format(*key), 0) for key in painted}
    fn.swap({sound[v, "1", k]: head[UNDER, v] for v in VOWELS for k in KINDS} | {near[v]: head[HALF, v] for v in VOWELS} |
            {rhyme[v, k]: head[FULL, v] for v, k in rhyme})
    rest = [more, *closing.values()]
    fn.scan_right([([head[key], tail[key]], {c: tail[key] for c in rest}) for key in head], {c: quiet for c in rest})
    flat = {part[UNDER, v]: final[UNDER, v, "flat"] for part in (head, tail) for v in VOWELS}
    chips = [(l, v) for l in (HALF, FULL) for v in VOWELS]
    fn.scan_left([([final[l, v, s] for l, v in chips for s in ("mid", "end")],
                   flat | {head[c]: final[*c, "start"] for c in chips} | {tail[c]: final[*c, "mid"] for c in chips})],
                 flat | {head[c]: final[*c, "single"] for c in chips} | {tail[c]: final[*c, "end"] for c in chips},
                 also=[quiet])
    fn.swap({final[UNDER, v, "flat"]: quiet for v in VOWELS}, "ss02")  # rhymes only: no underlines
    fn.paint({final[key]: mapping for key, mapping in painted.items()})

    # ------------------------------------------------------------ spacing
    pairs = kerning(plain, letters)
    index = {c: i + 1 for i, c in enumerate(letters)}
    looks = {c: [g.gid[char_map[ord(c)]]] + [m[g.gid[char_map[ord(c)]]] for (level, *_), m in painted.items() if level != FULL] for c in letters}
    side = {gid: index[c] for c in letters for gid in looks[c]}
    values = [[0] * (len(letters) + 1) for _ in range(len(letters) + 1)]
    for (a, b), k in pairs.items():
        values[index[a]][index[b]] = k
    gpos = otl.LayoutTable(otl.GPOS_EXTENSION)
    gpos.add(otl.PAIR, [otl.pair_by_class(side, side, values)], otl.IGNORE_MARKS, feature="kern")

    # ------------------------------------------------------------ assemble
    skippable = {g.gid[char_map[ord(c)]] for c in letters} | {gid for m in painted.values() for gid in m.values()}
    cells = set(range(first_cell, len(g.order))) | {p for layer in pictures for p in layer}
    classes = {i: 3 if i in cells else 2 if i in skippable else 1 for i in range(1, len(g.order))}
    ascent, descent = 930, -270
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(g.order)
    fb.setupCharacterMap(char_map)
    fb.setupGlyf(g.outlines)
    fb.setupHorizontalMetrics({n: (g.widths[n], getattr(fb.font["glyf"][n], "xMin", 0) or 0) for n in g.order})
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({
        "copyright": "Copyright 2026 The Slant Project Authors. Letterforms: Copyright 2020 The Archivo Project "
                     "Authors (https://github.com/Omnibus-Type/Archivo)",
        "familyName": FAMILY, "styleName": "Regular", "uniqueFontIdentifier": f"{FAMILY}-{VERSION}", "fullName": FAMILY,
        "version": f"Version {VERSION}", "psName": FAMILY,
        "licenseDescription": "This Font Software is licensed under the SIL Open Font License, Version 1.1.",
        "licenseInfoURL": "https://openfontlicense.org"})
    fb.setupOS2(fsType=0, sTypoAscender=ascent, sTypoDescender=descent, sTypoLineGap=0, usWinAscent=ascent, usWinDescent=-descent,
                usWeightClass=400, sCapHeight=686, sxHeight=526, version=4, fsSelection=0x40 | 0x80, achVendID="NONE")
    fb.setupPost(keepGlyphNames=False)
    fb.setupCOLR(g.layers, version=0)
    fb.setupCPAL([[oklch(*COLOURS[v]) for v in VOWELS] + [INK, XRAY]])
    for tag, data in {"GSUB": fn.gsub.compile(), "GPOS": gpos.compile(), "GDEF": otl.gdef(classes, fn.mark_sets)}.items():
        fb.font[tag] = DefaultTable(tag)
        fb.font[tag].data = data
    out.parent.mkdir(exist_ok=True)
    fb.save(out)
    woff = TTFont(out); woff.flavor = "woff2"; woff.save(out.with_suffix(".woff2"))
    print(f"{len(g.order)} glyphs ({drawn} drawable, {len(cells)} hidden), {len(fn.gsub.lookups)} lookups, "
          f"GSUB {len(fb.font['GSUB'].data) / 1e6:.2f} MB, ttf {out.stat().st_size / 1e6:.2f} MB, "
          f"woff2 {out.with_suffix('.woff2').stat().st_size / 1e6:.2f} MB")
    return {"order": g.order, "gid": g.gid, "char_map": char_map, "painted": painted, "first_cell": first_cell, "cells": cells}


if __name__ == "__main__":
    build(Net(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/net.npz"), ROOT / "dist/Slant.ttf")
