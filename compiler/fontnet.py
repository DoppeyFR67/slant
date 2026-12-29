"""Runs small neural nets inside a font's GSUB table.

The nets are made of lookup tables instead of multiplications. Every letter carries hidden
zero-width glyphs ("cells"), and which glyph sits there is that letter's current value.

    scan_right()  new value = rule[value of the cell before, already updated][own value]
    scan_left()   the same with the cell after: a second reading of the word, back to front
    layer()       one recurrent net layer, built from those two and a pair of trained tables
    paint()       swaps the visible letter based on its own cell

This file knows nothing about what the net was trained to do.

Glyph classes matter: letters must be GDEF class 2 (so rules can skip them), cells class 3,
and everything else (spaces, digits, punctuation) class 1, which is what ends a word.
"""
from __future__ import annotations

from collections import Counter
from math import ceil, sqrt

from otl import (CHAIN, GSUB_EXTENSION, IGNORE_BASES, IGNORE_LIGATURES, MULTIPLE, REVERSE, SINGLE, LayoutTable,
                 chain_by_class, chain_by_set, multiple, reverse, single)

Mapping = dict[int, int]


class FontNet:
    def __init__(self, feature: str = "ccmp"):
        self.gsub, self.feature = LayoutTable(GSUB_EXTENSION), feature
        self.mark_sets: list[tuple[int, ...]] = []
        self._shared: dict = {}

    def mark_set(self, *groups) -> int:
        """Index of the mark set holding these cells. A lookup using it cannot see any other cell."""
        key = tuple(sorted({g for group in groups for g in group}))
        if key not in self.mark_sets:
            self.mark_sets.append(key)
        return self.mark_sets.index(key)

    def _callable(self, mapping: Mapping, flag: int = 0, marks: int | None = None) -> int:
        """A substitution that only runs when another rule calls it. Equal ones are shared."""
        many = isinstance(next(iter(mapping.values())), tuple)
        key = (multiple(mapping) if many else single(mapping), flag, marks)
        if key not in self._shared:
            self._shared[key] = self.gsub.add(MULTIPLE if many else SINGLE, [key[0]], flag, marks)
        return self._shared[key]

    # ------------------------------------------------------------------ cells
    def add_cells(self, cell_for: Mapping):
        """Puts a cell in front of every letter: letter glyph -> cell glyph."""
        self.gsub.add(MULTIPLE, [multiple({g: [cell, g] for g, cell in cell_for.items()})], feature=self.feature)

    def swap(self, mapping: Mapping, feature: str | None = None):
        self.gsub.add(SINGLE, [single(mapping)], feature=feature or self.feature)

    # ------------------------------------------------------------------ reading a word in order
    def _visible(self, rows, *more):
        cells = []
        for neighbours, mapping in [*rows, *((m, m) for m in more)]:
            cells += [neighbours, mapping]
            if isinstance(mapping, dict):
                cells += [v if isinstance(v, tuple) else (v,) for v in mapping.values()]
        return self.mark_set(*cells)

    def scan_right(self, rows: list[tuple[list[int], Mapping]], default: Mapping, also=(), other: Mapping = {}):
        """rows: (which cells may stand before, what to turn this cell into). First match wins.

        `other` is for cells their row says nothing about, `default` for cells with none of these before them.
        A cell can also turn into two: {cell: (first, second)}.
        """
        flag, marks = IGNORE_LIGATURES, self._visible(rows, default, other, also)
        targets = {g: 1 for _, mapping in rows for g in mapping} | {g: 1 for m in (default, other) for g in m}
        rest = [self._callable(other, flag, marks)] if other else []
        actions = [[(0, a) for a in ([self._callable(m, flag, marks)] if m else []) + rest] for _, m in rows]
        # Two-step dispatch (which block of rows, then which row) costs ~2*sqrt(n) checks instead of n.
        size = ceil(sqrt(len(rows)))
        block_of, rules = {}, []
        for b, start in enumerate(range(0, len(rows), size)):
            part = range(start, min(start + size, len(rows)))
            inner = {g: i - start + 1 for i in part for g in rows[i][0]}
            block_of |= {g: b + 1 for g in inner}
            block = self.gsub.add(CHAIN, [chain_by_class(
                targets, {1: [([i - start + 1], [], [], actions[i]) for i in part]}, back=inner)], flag, marks)
            rules.append(([b + 1], [], [], [(0, block)]))
        if default:
            rules.append(([], [], [], [(0, self._callable(default, flag, marks))]))
        self.gsub.add(CHAIN, [chain_by_class(targets, {1: rules}, back=block_of)], flag, marks, self.feature)

    def scan_left(self, rows: list[tuple[list[int], Mapping]], default: Mapping, also=(), other: Mapping = {}):
        """Like scan_right(), but reads from the end of the word and looks at the cell after."""
        merged: dict[tuple, list[int]] = {}
        for neighbours, mapping in rows:
            merged.setdefault(tuple(mapping.items()), []).extend(neighbours)
        subtables = [reverse(dict(mapping), look=[cells]) for mapping, cells in merged.items() if mapping]
        if other:
            subtables.append(reverse(other, look=[[g for neighbours, _ in rows for g in neighbours]]))
        self.gsub.add(REVERSE, subtables + [reverse(default)], IGNORE_LIGATURES,
                      self._visible(rows, default, other, also), self.feature)

    def layer(self, src, memory, dst, remember, say, backwards: bool, spare=(), order=None):
        """One recurrent layer. src, memory and dst list the cell for every symbol, memory and answer.

            my memory = remember[memory of the letter before][my symbol]   (last row: first letter)
            my answer = say[my memory][my symbol]

        Reading forwards, a symbol turns into (answer, memory) in one go. Backwards rules can only swap
        one glyph for one other, so there the memory first gets a cell of its own, a `spare` copy of the
        symbol, and the answer is looked up in a second pass. `order` tries the likeliest memories first.
        """
        order = range(len(memory)) if order is None else order
        if not backwards:
            rows = [{s: (dst[say[m][j]], memory[m]) for j, (s, m) in enumerate(zip(src, row))} for row in remember]
            usual, special = self._split(memory, rows, order)
            return self.scan_right(special, rows[-1], other=usual)
        self.gsub.add(MULTIPLE, [multiple({s: (c, s) for s, c in zip(src, spare)})], feature=self.feature)
        rows = [{c: memory[m] for c, m in zip(spare, row)} for row in remember]
        usual, special = self._split(memory, rows, order)
        self.scan_left(special, rows[-1], other=usual)
        usual, special = self._split(memory, [{s: dst[o] for s, o in zip(src, row)} for row in say], order)
        self.scan_right(special, {}, other=usual)

    @staticmethod
    def _split(memory, rows, order):
        """The most common entry per symbol, and for every memory only the entries that differ from it."""
        usual = {s: Counter(rows[k][s] for k in order).most_common(1)[0][0] for s in rows[0]}
        return usual, [([memory[k]], {s: v for s, v in rows[k].items() if v != usual[s]}) for k in order]

    # ------------------------------------------------------------------ across the whole line
    def partner(self, mapping: Mapping, partners, also=()):
        """Applies `mapping` to a cell if any of `partners` stands anywhere else on the same line.

        The trick: this lookup is blind to everything except these cells, so however far apart two
        of them are, to this rule they are next-door neighbours.
        """
        marks = self.mark_set(mapping, partners, also)
        hit = self._callable(mapping)
        cells = list(mapping)
        self.gsub.add(CHAIN, [chain_by_set([cells], back=[partners], actions=[(0, hit)]),
                              chain_by_set([cells], look=[partners], actions=[(0, hit)])],
                      IGNORE_BASES | IGNORE_LIGATURES, marks, self.feature)

    def last_on_line(self, mapping: Mapping, among):
        """Applies `mapping` to a cell when none of `among` follows it on the line."""
        cells = list(mapping)
        self.gsub.add(CHAIN, [chain_by_set([cells], look=[among]),
                              chain_by_set([cells], actions=[(0, self._callable(mapping))])],
                      IGNORE_BASES | IGNORE_LIGATURES, self.mark_set(mapping, among), self.feature)

    # ------------------------------------------------------------------ output
    def paint(self, variants: dict[int, Mapping]):
        """variants[cell] maps letter glyph -> the glyph to show when its cell holds that value."""
        letters = {g for mapping in variants.values() for g in mapping}
        letter_class = len(variants) + 1
        classes = {cell: i + 1 for i, cell in enumerate(variants)} | {g: letter_class for g in letters}
        marks = self.mark_set(variants)
        rules = {i + 1: [([], [letter_class], [], [(1, self._callable(mapping, 0, marks))])]
                 for i, mapping in enumerate(variants.values())}
        self.gsub.add(CHAIN, [chain_by_class(classes, rules, start=list(variants))], 0, marks, self.feature)
