"""Improves a trained student after it has been frozen into tables.

Training with on/off neurons only finds roughly the right tables. But tables can be improved directly:

1. what_if() estimates, for every cell of every table, what each other entry would cost over all words. It
   works like backpropagation, with "what if this were symbol 17 instead?" in place of gradients.
2. exactly() takes the most promising entries per cell and measures their real effect, thousands at a time.
3. Changes that help are made together, and only kept if the score over all words really gets better.
4. split() looks for words that share a memory or a symbol but should be told apart, and gives some of them a
   copy of it. That changes nothing yet, but the two can be treated differently from then on. Many cells are
   never used, so there is room for that.
5. push() gets the search out of dead ends: for a few rounds, common words that are still wrong count more and
   more. A few normal rounds repair the damage, and the result is only kept if it is better overall.
6. The font only stores cells that differ from the usual entry for their symbol, and every such cell has to pay
   for its bytes (--price). So rules that only help one odd word go. That keeps the font small and makes the
   net better at words it has never seen.

    python train/polish.py NAME        (build/student_NAME.pt -> build/student_NAME_polished.pt)
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DEVICE, IS_STRONG, LABELS, PAD, ROOT, load, score, simplify
from student import run_tables

CHUNK = 6_000_000  # words x memories handled at once


def reading_order(i: int, first_backwards: bool, letters: int):
    return range(letters - 1, -1, -1) if bool(i % 2) != first_backwards else range(letters)


def read(i, table, s, first_backwards):
    """Runs layer i over words given as symbols (words, letters). Returns memory before and after each letter, and answers."""
    remember, say = table
    state, before, memory = torch.full((len(s),), len(remember) - 1, device=s.device), torch.empty_like(s), torch.empty_like(s)
    for t in reading_order(i, first_backwards, s.shape[1]):
        before[:, t] = state
        state = memory[:, t] = remember[state, s[:, t]]
    return before, memory, say[memory, s]


class Words:
    """Training words in batches of equal length, with the cost of every possible label on every letter."""

    def __init__(self, x, y, soft, pick, vowels: float, common, truth: float = 0.65):
        length = (x != PAD).sum(1)
        self.batches, self.common = [], []
        for n in reversed(length.unique().tolist()):  # longest first, so that later ones fit into the same memory
            for idx in (length == n).nonzero()[:, 0].split(24_000):
                target = soft[idx, :n].float()
                target = target / target.sum(-1, keepdim=True).clamp_min(1e-6)
                known = (y[idx, :n] >= 0)[..., None]
                target = torch.where(known, (1 - truth) * target + truth * F.one_hot(y[idx, :n].clamp(min=0), len(LABELS)), target)
                weight = pick[idx][:, None] * (1 + (vowels - 1) * target[..., IS_STRONG.to(x.device)].sum(-1))
                self.batches.append((x[idx, :n], (1 - target) * weight[..., None]))
                self.common.append(common[idx])
        scale = sum(float(c.amax(-1).sum()) for _, c in self.batches)
        for _, cost in self.batches:
            cost /= scale
        self.extra = [torch.ones(len(x), device=x.device) for x, _ in self.batches]

    def wrong(self, tables, first_backwards: bool):
        """For every batch: which common words are still wrong."""
        for (x, cost), common in zip(self.batches, self.common):
            for i, table in enumerate(tables):
                x = read(i, table, x, first_backwards)[2]
            yield common & (cost.gather(2, x[..., None])[..., 0] > 1.0001 * cost.amin(-1)).any(1)

    def push(self, tables, first_backwards: bool, up: float) -> int:
        """Makes common words that are still wrong `up` times as important as before, up=0 makes all normal again.

        Returns how many common words are wrong.
        """
        count = 0
        for (_, cost), old, wrong in zip(self.batches, self.extra, self.wrong(tables, first_backwards)):
            new = torch.where(wrong, old * up, old) if up else torch.ones_like(old)
            cost *= (new / old)[:, None, None]
            old.copy_(new)
            count += int(wrong.sum())
        return count

    def record(self, tables, first_backwards):
        """Records the scoring of all words as one CUDA graph, so that every later test takes milliseconds."""
        self.total, self.graph = torch.zeros((), device=DEVICE), torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            total = 0.0
            for x, cost in self.batches:
                for i, table in enumerate(tables):
                    x = read(i, table, x, first_backwards)[2]
                total = total + cost.gather(2, x[..., None]).sum()
            self.total.copy_(total)

    def cost(self) -> float:
        self.graph.replay()
        return self.total.item()


@torch.no_grad()
def walk_back(tables, words: Words, first_backwards: bool, share: float = 1.0, down_to: int = 0):
    """Goes through all words and back through the net, like backpropagation with "what if" in place of gradients.

    Yields, letter by letter: what every letter went through in each layer, the layer, the letter, and what the
    words would cost with every other memory and every other answer there, if nothing else changed. That is exact
    for one answer of the last layer, and an estimate where a change ripples through a whole word.
    """
    for x_all, cost_all in words.batches:
        keep = (torch.rand(len(x_all), device=DEVICE) < share).nonzero()[:, 0]
        for part in keep.split(max(1, CHUNK // max(len(o) for _, o in tables))):
            x, cost = x_all[part], cost_all[part]
            seen, s = [], x
            for i, table in enumerate(tables):
                before, memory, answer = read(i, table, s, first_backwards)
                seen.append((s, before, memory)); s = answer
            for i in reversed(range(down_to, len(tables))):
                (remember, say), (s, before, memory) = tables[i], seen[i]
                M, S = say.shape
                each, upstream = torch.arange(S, device=DEVICE), torch.empty(*s.shape, S, device=DEVICE) if i > down_to else None
                after = torch.zeros(len(x), M, device=DEVICE)  # cost of the letters still to be read, for every memory
                for t in reversed(reading_order(i, first_backwards, x.shape[1])):
                    now = s[:, t]
                    memories = cost[:, t].gather(1, say[:, now].T) + after
                    yield seen, i, t, memories, cost[:, t]
                    if i > down_to:
                        then = remember[before[:, t]]
                        upstream[:, t] = cost[:, t].gather(1, say[then, each]) + after.gather(1, then)
                    after = memories.gather(1, remember[:-1][:, now].T)
                cost = upstream


@torch.no_grad()
def in_use(tables, words: Words, first_backwards: bool):
    """For every table: which cells any word reaches."""
    used = [[torch.zeros(t.numel(), dtype=torch.bool, device=DEVICE) for t in pair] for pair in tables]
    for x, _ in words.batches:
        for i, table in enumerate(tables):
            before, memory, answer = read(i, table, x, first_backwards)
            S = table[1].shape[1]
            used[i][0][(before * S + x).flatten()] = True
            used[i][1][(memory * S + x).flatten()] = True
            x = answer
    return used


@torch.no_grad()
def usual_entries(tables, used):
    """For every table and symbol: the entry most cells in use hold. The font only stores cells that differ."""
    return [[torch.zeros(int(t.max()) + 1, t.shape[1], device=DEVICE).scatter_add_(0, t, u.view_as(t).float()).argmax(0)
             for t, u in zip(pair, reached)] for pair, reached in zip(tables, used)]


@torch.no_grad()
def what_if(tables, words: Words, first_backwards: bool, share: float, used):
    """For every cell in use: the summed cost of each entry it could hold. Returns the cells and these costs."""
    row = [[u.cumsum(0) - 1 for u in pair] for pair in used]
    ifs = [[torch.zeros(int(u.sum()), n, device=DEVICE) for u, n in zip(pair, (len(o), out))] for pair, (_, o), out in
           zip(used, tables, [o.shape[1] for _, o in tables[1:]] + [len(LABELS)])]
    for seen, i, t, memories, answers in walk_back(tables, words, first_backwards, share):
        s, before, memory = seen[i]
        S = tables[i][1].shape[1]
        ifs[i][0].index_add_(0, row[i][0][before[:, t] * S + s[:, t]], memories)
        ifs[i][1].index_add_(0, row[i][1][memory[:, t] * S + s[:, t]], answers)
    return [[(u.nonzero()[:, 0], costs) for u, costs in zip(*pairs)] for pairs in zip(used, ifs)]


@torch.no_grad()
def grow(tables, size: int):
    """Adds unused memories and symbols, up to `size` per layer: room for split()."""
    for i, (remember, say) in enumerate(tables):
        (M, S), more = say.shape, max(0, size - len(say))
        wide = max(S, size) if i else S  # the first layer's symbols are the letters
        rows = lambda table: F.pad(table, (0, wide - S))
        tables[i] = [torch.cat([rows(remember[:M]), torch.zeros(more, wide, dtype=torch.long, device=DEVICE), rows(remember[M:])]),
                     torch.cat([rows(say), torch.zeros(more, wide, dtype=torch.long, device=DEVICE)])]


@torch.no_grad()
def exactly(tables, words: Words, first_backwards: bool, i: int, kind: int, ideas: torch.Tensor):
    """The true gain of each idea on its own. ideas: (cells, k) new entries, -1 for none."""
    flat, S = tables[i][kind].view(-1), tables[i][1].shape[1]
    gain = torch.zeros(ideas.shape, device=DEVICE)
    worth = (ideas >= 0).any(1)
    for x, cost in words.batches:
        s, n = x, x.shape[1]
        for j in range(i):
            s = read(j, tables[j], s, first_backwards)[2]
        before, memory, answer = read(i, tables[i], s, first_backwards)
        cell = (memory if kind else before) * S + s
        for j in range(i + 1, len(tables)):
            answer = read(j, tables[j], answer, first_backwards)[2]
        base = cost.gather(2, answer[..., None])[..., 0].sum(1)
        again = ((cell[:, :, None] == cell[:, None, :]).tril(-1)).any(2)  # a word can use the same cell twice
        w, t = (worth[cell] & ~again).nonzero(as_tuple=True)
        where = cell[w, t]
        options = ideas[where]
        r, k = (options >= 0).nonzero(as_tuple=True)
        for part in torch.arange(len(r), device=DEVICE).split(1_500_000):
            word, here, new, pick = w[r[part]], where[r[part]], options[r[part], k[part]], k[part]
            sym = s[word]
            if kind:
                at = memory[word] * S + sym
                out = torch.where(at == here[:, None], new[:, None], flat[at])
            else:
                state, mem = torch.full((len(word),), len(tables[i][0]) - 1, device=DEVICE), torch.empty_like(sym)
                for t2 in reading_order(i, first_backwards, n):
                    at = state * S + sym[:, t2]
                    state = mem[:, t2] = torch.where(at == here, new, flat[at])
                out = tables[i][1][mem, sym]
            for j in range(i + 1, len(tables)):
                out = read(j, tables[j], out, first_backwards)[2]
            total = cost[word[:, None], torch.arange(n, device=DEVICE), out].sum(1)
            gain.view(-1).index_add_(0, here * ideas.shape[1] + pick, base[word] - total)
    return gain


@torch.no_grad()
def split(tables, words: Words, first_backwards: bool, i: int, symbols: bool, most: int, price: float) -> str:
    """Finds letters that share a memory of layer i, or a symbol it is given, but should be told apart.

    A group of letters gets a copy of that memory (or symbol) in cells that no word uses. That changes nothing
    yet, but from then on polishing can treat the two differently. Only looks at groups that show up in common
    words that are still wrong.
    """
    remember, say = tables[i]
    (M, S), width = say.shape, remember.numel()

    def groups(seen, t=slice(None)):
        """Per letter: the group for its remember cell, that cell, the group for its say cell, that cell."""
        s, before, memory = seen[i]
        r, o = before * S + s, memory * S + s
        if symbols:  # who sent this symbol?
            (s, _, memory) = seen[i - 1]
            own = memory * tables[i - 1][1].shape[1] + s
            return own[:, t], r[:, t], own[:, t], o[:, t]
        ahead = torch.full_like(r, -1)  # which cell led to the memory that this letter starts with?
        if list(reading_order(i, first_backwards, 2))[0]:
            ahead[:, :-1] = r[:, 1:]
        else:
            ahead[:, 1:] = r[:, :-1]
        return ahead[:, t], r[:, t], r[:, t], o[:, t]

    def forwards(x):
        seen, s = [], x
        for j in range(i + 1):
            before, memory, answer = read(j, tables[j], s, first_backwards)
            seen.append((s, before, memory)); s = answer
        return groups(seen)

    picked = torch.zeros(tables[i - 1][1].numel() if symbols else width, dtype=torch.bool, device=DEVICE)
    for (x, _), wrong in zip(words.batches, words.wrong(tables, first_backwards)):
        if wrong.any():
            picked[forwards(x[wrong])[2]] = True
    taken, keys = [torch.zeros(n, dtype=torch.bool, device=DEVICE) for n in (width, M * S)], [[], []]
    for x, _ in words.batches:
        lead, r, own, o = (v.flatten() for v in forwards(x))
        taken[0][r] = True; taken[1][o] = True
        for found, group, cell, n in ((keys[0], lead, r, width), (keys[1], own, o, M * S)):
            use = (group >= 0) & picked[group.clamp(min=0)]
            found.append((group[use] * n + cell[use]).unique())
    keys = [torch.cat(k).unique() for k in keys]
    while sum(len(k) for k in keys) > 400_000:  # too many at once: leave half of the groups for next time
        picked &= torch.rand(len(picked), device=DEVICE) < 0.5
        keys = [k[picked[k // n]] for k, n in zip(keys, (width, M * S))]
    if min(len(k) for k in keys) == 0:
        return "-"
    wish = [torch.zeros(len(k), n, device=DEVICE) for k, n in
            zip(keys, (M, tables[i + 1][1].shape[1] if i + 1 < len(tables) else len(LABELS)))]
    for seen, j, t, memories, answers in walk_back(tables, words, first_backwards, 1.0, i):
        if j == i:
            lead, r, own, o = groups(seen, t)
            for total, known, key, cost in ((wish[0], keys[0], lead * width + r, memories), (wish[1], keys[1], own * M * S + o, answers)):
                at = torch.searchsorted(known, key).clamp(max=len(known) - 1)
                use = known[at] == key
                total.index_add_(0, at[use], cost[use])
    gain, usual = torch.zeros(len(picked), device=DEVICE), usual_entries([tables[i]], [taken])[0]
    for total, known, n, table, plain in zip(wish, keys, (width, M * S), (remember, say), usual):
        have = table.view(-1)[known % n]
        gain.index_add_(0, known // n, total.gather(1, have[:, None])[:, 0] - total.amin(1) - price * (have != plain[known % n % S]))
    del wish
    best = gain.topk(min(most, len(gain)))
    order = best.indices[best.values > 1e-7].tolist()

    uses = {}
    for kind, (known, n) in enumerate(zip(keys, (width, M * S))):
        for key in known.tolist():
            uses.setdefault(key // n, ([], []))[kind].append(key % n)
    r, o, done = remember.cpu().numpy(), say.cpu().numpy(), 0
    free = [(~taken[0]).view(M + 1, S).cpu().numpy(), (~taken[1]).view(M, S).cpu().numpy()]
    sender = tables[i - 1][1].cpu().numpy() if symbols else r
    full = (~free[0]).sum(0) + (~free[1]).sum(0) if symbols else (~free[0][:M]).sum(1) + (~free[1]).sum(1)
    for group in order:
        cells = [np.array(c, dtype=np.int64) for c in uses[group]]
        rows, cols = [c // S for c in cells], [c % S for c in cells]
        if symbols:
            room = free[0][rows[0]].all(0) & free[1][rows[1]].all(0)
        else:
            room = free[0][:M, cols[0]].all(1) & free[1][:, cols[1]].all(1)
        if not room.any():
            continue
        new = int(np.where(room, full, -1).argmax())  # the fullest one that fits
        sender.reshape(-1)[group] = new
        for kind, table in enumerate((r, o)):
            at = (rows[kind], new) if symbols else (new, cols[kind])
            table[at] = table[rows[kind], cols[kind]]
            free[kind][at] = False
        full[new] += sum(map(len, cells)); done += 1
    remember.copy_(torch.from_numpy(r)); say.copy_(torch.from_numpy(o))
    if symbols:
        tables[i - 1][1].copy_(torch.from_numpy(sender))
    return f"{done}/{len(order)}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--out", help="name to save under (default: NAME_polished)")
    a.add_argument("--minutes", type=float, default=15)
    a.add_argument("--vowels", type=float, default=2, help="how much more a stressed vowel counts than other letters")
    a.add_argument("--common", type=float, default=0.3, help="share of the score that goes by how often a word is used")
    a.add_argument("--share", type=float, default=0.3, help="share of the words looked at in the first round")
    a.add_argument("--grow", type=int, default=1024, help="add unused memories and symbols first, up to this many per layer")
    a.add_argument("--split", type=int, default=20_000, help="most memories and symbols to split per layer and cycle")
    a.add_argument("--push", type=float, default=1.5, help="how much more a wrong common word counts every round, 0 for never")
    a.add_argument("--known", type=int, default=20_000, help="how many words count as common for --push")
    a.add_argument("--cycle", type=int, default=8, help="rounds from one push to the next")
    a.add_argument("--price", type=float, default=2e-7, help="how much of the score a cell has to be worth to be stored")
    a.add_argument("--ideas", type=int, default=4, help="entries measured exactly per cell")
    a.add_argument("--every", type=int, default=8, help="rounds between progress lines")
    args = a.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.72)  # beyond this, Windows starts to swap and all gets slow
    d = load()
    z = torch.load(ROOT / "build/lessons.pt", map_location=DEVICE)
    y, soft = simplify(z["x"], z["y"], z["soft"])
    dx, dy, side, freq = (d[k].to(DEVICE) for k in ("x", "y", "split", "freq"))
    # The lessons start with the dictionary's training words. Give the ones people really use an extra push.
    use = freq[side == 0].clamp(max=0.01)
    pick = z["pick"] * (1 - args.common)
    pick[:len(use)] += args.common * use / use.sum()
    common = torch.zeros(len(pick), dtype=torch.bool, device=DEVICE)
    common[freq[side == 0].topk(args.known).indices] = True
    words = Words(z["x"], y, soft, pick, args.vowels, common)
    del z, y, soft, pick
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    saved = torch.load(ROOT / f"build/student_{args.name}.pt", map_location=DEVICE)
    tables, first = [[r.long(), o.long()] for r, o in saved["tables"]], saved["backwards_first"]
    if args.grow:
        grow(tables, args.grow)

    def grade():
        guess, tune, used, top = run_tables(tables, dx, first), side == 1, freq > 0, freq.topk(5000).indices
        a, b, c = score(guess[tune], dy[tune]), score(guess[used], dy[used], freq[used]), score(guess[top], dy[top])
        return a, b, f"new {a['vowel']} {a['rhyme']} everyday {b['vowel']} {b['rhyme']} top 5000 {c['vowel']} {c['rhyme']}"

    def bill() -> float:
        """What all the cells cost that the font has to store."""
        used = in_use(tables, words, first)
        return args.price * sum(int((u.view_as(t) & (t != e)).sum()) for pair, reached, entries in
                                zip(tables, used, usual_entries(tables, used)) for t, u, e in zip(pair, reached, entries))

    def restore():
        for pair, saved_pair in zip(tables, keep):
            pair[0].copy_(saved_pair[0]); pair[1].copy_(saved_pair[1])

    words.record(tables, first)
    now, start, rounds, tested, wrong = words.cost(), time.time(), 0, 0, 0
    best, keep, late = now + bill(), [[t.clone() for t in pair] for pair in tables], False

    def adopt(table, cells, entries, gain, saves, depth=0) -> float:
        """Makes these changes together. If they get in each other's way, tries smaller groups."""
        nonlocal now, tested
        old = table[cells].clone()
        table[cells] = entries
        after = words.cost(); tested += 1
        won = now - after + float(saves.sum())
        if won > 0.4 * float(gain.sum()):
            now = after
            return won
        table[cells] = old
        if len(cells) < 2 or depth > 5:
            return 0.0
        half = torch.rand(len(cells), device=DEVICE) < 0.5
        return sum(adopt(table, cells[h], entries[h], gain[h], saves[h], depth + 1) for h in (half, ~half) if h.any())

    print(f"start: cost {now:.4f}", grade()[2], flush=True)
    while (progress := (time.time() - start) / (60 * args.minutes)) < 1:
        phase = rounds % args.cycle
        if phase == 0 and not late:
            wrong, now, note = words.push(tables, first, 0), words.cost(), "kept"
            total = now + bill()
            if total > best + 1e-6:
                note = "dropped"
                restore()
                now = words.cost()
            best, keep = min(total, best), [[t.clone() for t in pair] for pair in tables]
            late = progress > 0.85  # the last stretch is plain polishing
            text = grade()[2]
            stored = f"{best - now:.4f} for storage" if args.price else ""
            splits = [split(tables, words, first, i, kind, args.split, args.price) for i in range(len(tables)) for kind in (False, True)
                      if (i or not kind)] if args.split and not late else []
            print(f"  {note}: cost {now:.5f} {stored}, {wrong} common words wrong | {text} | split", *splits, f"| {time.time() - start:.0f}s", flush=True)
            assert abs(words.cost() - now) < 1e-5, "splitting must not change anything"
        if args.push and not late:
            words.push(tables, first, args.push if phase < args.cycle // 2 else 0 if phase == args.cycle // 2 else 1)
        now = words.cost()
        used = in_use(tables, words, first)
        usual = usual_entries(tables, used)
        ifs, gains = what_if(tables, words, first, min(1.0, args.share + (1 - args.share) * progress * 1.5), used), {}
        for i in reversed(range(len(tables))):
            for kind in (1, 0):
                table, (cells, costs) = tables[i][kind].view(-1), ifs[i][kind]
                have = costs.gather(1, table[cells][:, None])
                costs.scatter_(1, table[cells][:, None], float("inf"))
                cheap, best_ideas = costs.topk(args.ideas, 1, largest=False)
                best_ideas[(cheap >= have) | (have <= 0)] = -1
                ideas = torch.full((len(table), args.ideas + 1), -1, device=DEVICE)
                ideas[cells, :-1] = best_ideas
                plain = usual[i][kind].repeat(len(tables[i][kind]))
                if args.price:  # going back to the usual entry is always worth a look
                    ideas[cells, -1] = torch.where(table != plain, plain, -1)[cells]
                ifs[i][kind] = costs = have = cheap = best_ideas = None  # makes room
                saves = args.price * ((table != plain).float()[:, None] - (ideas != plain[:, None]).float())
                gain, which = (exactly(tables, words, first, i, kind, ideas) + saves).max(1)
                cells = (gain > 1e-9).nonzero()[:, 0]
                if len(cells):
                    which = which[cells]
                    gains[f"{i}{'RS'[kind]}"] = 100 * adopt(table, cells, ideas[cells, which], gain[cells], saves[cells, which])
        rounds += 1
        if rounds % args.every == 0 or rounds <= 2:
            print(f"round {rounds} {time.time() - start:.0f}s cost {now:.4f} ({tested} tests)",
                  " ".join(f"{k} {v:.2f}" for k, v in gains.items()), "|", grade()[2], flush=True)
    words.push(tables, first, 0)
    now = words.cost()
    if now + bill() > best:  # time ran out before the last push was repaired
        restore()
        now = words.cost()
    new, daily, text = grade()
    torch.save(saved | {"tables": [(r.cpu(), o.cpu()) for r, o in tables], "result": {"new words": new, "everyday": daily}},
               ROOT / f"build/student_{args.out or args.name + '_polished'}.pt")
    print("FINAL", rounds, "rounds", f"cost {now:.4f}", text, f"peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
