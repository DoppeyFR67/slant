"""A tiny assembler for the GSUB and GPOS tables.

A neural net compiled to font rules needs thousands of lookups with big, dense rows.
fontTools can build those, but slowly and without sharing rows, so this module writes
the binary table directly:

* every lookup is an Extension lookup, so its data can sit anywhere in the table
* identical subtables are stored once

Glyphs are plain integer glyph ids everywhere in this file.
"""
from __future__ import annotations

from struct import pack

SINGLE, MULTIPLE, CHAIN, REVERSE = 1, 2, 6, 8  # GSUB lookup types
PAIR = 2  # GPOS lookup type
GSUB_EXTENSION, GPOS_EXTENSION = 7, 9

IGNORE_BASES, IGNORE_LIGATURES, IGNORE_MARKS, USE_MARK_SET = 0x0002, 0x0004, 0x0008, 0x0010


def u16(*values: int) -> bytes:
    return pack(f">{len(values)}H", *values)


def coverage(gids) -> bytes:
    gids = sorted(set(gids))
    ranges: list[list[int]] = []
    for g in gids:
        if ranges and g == ranges[-1][1] + 1:
            ranges[-1][1] = g
        else:
            ranges.append([g, g])
    if 6 * len(ranges) < 2 * len(gids):
        out, index = u16(2, len(ranges)), 0
        for first, last in ranges:
            out += u16(first, last, index)
            index += last - first + 1
        return out
    return u16(1, len(gids), *gids)


def class_def(classes: dict[int, int]) -> bytes:
    items = sorted((g, c) for g, c in classes.items() if c)
    ranges: list[list[int]] = []
    for g, c in items:
        if ranges and ranges[-1][1] == g - 1 and ranges[-1][2] == c:
            ranges[-1][1] = g
        else:
            ranges.append([g, g, c])
    first, last = items[0][0], items[-1][0]
    if 4 + 6 * len(ranges) <= 6 + 2 * (last - first + 1):
        return u16(2, len(ranges)) + b"".join(u16(*r) for r in ranges)
    lookup = dict(items)
    return u16(1, first, last - first + 1, *[lookup.get(g, 0) for g in range(first, last + 1)])


class _Body:
    """Bytes that grow behind a fixed-size header; identical chunks are reused."""

    def __init__(self, header_size: int):
        self.base, self.data, self.seen = header_size, b"", {}

    def put(self, chunk: bytes) -> int:
        if chunk not in self.seen:
            self.seen[chunk] = self.base + len(self.data)
            self.data += chunk
        offset = self.seen[chunk]
        if offset > 0xFFFF:
            raise OverflowError("subtable is larger than 64 KB")
        return offset


def single(mapping: dict[int, int]) -> bytes:
    src = sorted(mapping)
    return u16(2, 6 + 2 * len(src), len(src), *[mapping[g] for g in src]) + coverage(src)


def multiple(mapping: dict[int, tuple[int, ...]]) -> bytes:
    src = sorted(mapping)
    body = _Body(6 + 2 * len(src))
    offsets = [body.put(u16(len(mapping[g]), *mapping[g])) for g in src]
    cov = body.put(coverage(src))
    return u16(1, cov, len(src), *offsets) + body.data


def chain_by_class(inputs: dict[int, int], rules: dict[int, list], back: dict[int, int] | None = None,
                   look: dict[int, int] | None = None, start: list[int] | None = None) -> bytes:
    """Chained context, format 2.

    inputs/back/look map glyph id -> class. `rules` maps the class of the first input glyph to
    an ordered list of (back classes nearest-first, further input classes, look classes, actions),
    where an action is (position in the input, lookup index). First match wins.
    `start` limits which glyphs may begin a match (default: every glyph in `inputs`).
    """
    top = max(rules)
    body = _Body(12 + 2 * (top + 1))
    cov = body.put(coverage(start if start is not None else inputs))
    input_def = body.put(class_def(inputs))
    back_def = body.put(class_def(back or inputs))
    look_def = body.put(class_def(look or inputs))
    sets = []
    for c in range(top + 1):
        if c not in rules:
            sets.append(0)
            continue
        rule_body = _Body(2 + 2 * len(rules[c]))
        offsets = []
        for b, i, l, actions in rules[c]:
            offsets.append(rule_body.put(
                u16(len(b), *b, len(i) + 1, *i, len(l), *l, len(actions), *[v for a in actions for v in a])))
        sets.append(body.put(u16(len(offsets), *offsets) + rule_body.data))
    return u16(2, cov, back_def, input_def, look_def, top + 1, *sets) + body.data


def chain_by_set(inputs: list, back: list = (), look: list = (), actions: list = ()) -> bytes:
    """Chained context, format 3: one glyph set per position. `back` is nearest-first."""
    body = _Body(10 + 2 * (len(back) + len(inputs) + len(look)) + 4 * len(actions))
    b = [body.put(coverage(s)) for s in back]
    i = [body.put(coverage(s)) for s in inputs]
    l = [body.put(coverage(s)) for s in look]
    return (u16(3, len(b), *b, len(i), *i, len(l), *l, len(actions), *[v for a in actions for v in a]) + body.data)


def reverse(mapping: dict[int, int], look: list = (), back: list = ()) -> bytes:
    """Reverse chaining single substitution: the only rule type that runs right to left."""
    src = sorted(mapping)
    body = _Body(10 + 2 * (len(back) + len(look) + len(src)))
    cov = body.put(coverage(src))
    b = [body.put(coverage(s)) for s in back]
    l = [body.put(coverage(s)) for s in look]
    return (u16(1, cov, len(b), *b, len(l), *l, len(src), *[mapping[g] for g in src]) + body.data)


def pair_by_class(first: dict[int, int], second: dict[int, int], values: list[list[int]]) -> bytes:
    """Kerning: values[class of left glyph][class of right glyph] changes the space between them."""
    count1, count2 = len(values), len(values[0])
    body = _Body(16 + 2 * count1 * count2)
    offsets = body.put(coverage(first)), body.put(class_def(first)), body.put(class_def(second))
    cells = b"".join(pack(f">{count2}h", *row) for row in values)
    return u16(2, offsets[0], 4, 0, offsets[1], offsets[2], count1, count2) + cells + body.data


class LayoutTable:
    """GSUB or GPOS, depending on which extension lookup type it is given."""

    def __init__(self, extension: int):
        self.extension = extension
        self.lookups: list[tuple[int, int, int | None, list[bytes]]] = []
        self.features: dict[str, list[int]] = {}

    def add(self, kind: int, subtables: list[bytes], flag: int = 0, mark_set: int | None = None,
            feature: str | None = None) -> int:
        """Add a lookup and return its index. Without `feature` it only runs when a rule calls it."""
        if mark_set is not None:
            flag |= USE_MARK_SET
        self.lookups.append((kind, flag, mark_set, subtables))
        index = len(self.lookups) - 1
        if feature:
            self.features.setdefault(feature, []).append(index)
        return index

    def compile(self) -> bytes:
        tags = sorted(self.features)
        lang_sys = u16(0, 0xFFFF, len(tags), *range(len(tags)))
        script = u16(4, 0) + lang_sys
        scripts = [b"DFLT", b"latn"]
        script_list = u16(len(scripts))
        for tag in scripts:
            script_list += tag + u16(2 + 6 * len(scripts))
        script_list += script

        body, records = b"", b""
        for tag in tags:
            records += tag.encode() + u16(2 + 6 * len(tags) + len(body))
            body += u16(0, len(self.features[tag]), *self.features[tag])
        feature_list = u16(len(tags)) + records + body

        # Lookup headers first, then all extension records, then the shared data.
        header_at, at = [], 2 + 2 * len(self.lookups)
        for _, _, mark_set, subtables in self.lookups:
            header_at.append(at)
            at += 6 + 2 * len(subtables) + (2 if mark_set is not None else 0)
        ext_at = at
        data_at = ext_at + 8 * sum(len(s) for *_, s in self.lookups)
        if header_at and header_at[-1] > 0xFFFF:
            raise OverflowError("too many lookups")

        headers, exts, data, seen = b"", bytearray(), bytearray(), {}
        for (kind, flag, mark_set, subtables), here in zip(self.lookups, header_at):
            offsets = []
            for sub in subtables:
                if sub not in seen:
                    if len(data) % 2:
                        data += b"\0"
                    seen[sub] = data_at + len(data)
                    data += sub
                record_at = ext_at + len(exts)
                offsets.append(record_at - here)
                exts += u16(1, kind) + pack(">I", seen[sub] - record_at)
            headers += u16(self.extension, flag, len(subtables), *offsets)
            if mark_set is not None:
                headers += u16(mark_set)
        lookup_list = u16(len(self.lookups), *header_at) + headers + bytes(exts) + bytes(data)

        s, f = 10, 10 + len(script_list)
        return u16(1, 0, s, f, f + len(feature_list)) + script_list + feature_list + lookup_list


def gdef(glyph_classes: dict[int, int], mark_sets: list) -> bytes:
    """Glyph classes (1 base, 2 ligature, 3 mark) and the mark sets that lookups filter by."""
    classes = class_def(glyph_classes)
    header = 14
    sets_at = header + len(classes)
    offsets, data = [], b""
    for gids in mark_sets:
        offsets.append(4 + 4 * len(mark_sets) + len(data))
        data += coverage(gids)
    sets = u16(1, len(mark_sets)) + b"".join(pack(">I", o) for o in offsets) + data
    return u16(1, 2, header, 0, 0, 0, sets_at) + classes + sets
