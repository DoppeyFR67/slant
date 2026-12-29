"""Writes a trained student as plain tables: data/net.npz, the only thing the font builder needs.

    python train/export.py NAME          (reads build/student_NAME.pt)
    python train/export.py NAME --test   (also scores it on the test words, which nothing was tuned on)

For every layer i: remember{i}, say{i} and order{i} (memories that can occur, most used first).
"""
import json
import sys

import numpy as np
import torch

from common import DEVICE, PAD, ROOT, load, score
from student import run_tables


def reachable(remember, say, symbols):
    """Memories and answers that can come up for any spelling at all, given the symbols that can."""
    found = new = torch.unique(remember[-1][symbols])
    while len(new):
        step = torch.unique(remember[new][:, symbols])
        new = step[~torch.isin(step, found)]
        found = torch.cat([found, new])
    return found, torch.unique(say[found][:, symbols])


@torch.no_grad()
def usage(tables, x, weight, first_backwards):
    """How often each memory of each layer comes up in everyday text."""
    v, mask, counts = x.T.clone(), x.T != PAD, []
    v[~mask] = 0
    for i, (remember, say) in enumerate(tables):
        T, state = len(v), torch.full((v.shape[1],), len(remember) - 1, device=v.device)
        memory = torch.zeros_like(v)
        for t in (range(T - 1, -1, -1) if bool(i % 2) != first_backwards else range(T)):
            state = torch.where(mask[t], remember[state, v[t]], state)
            memory[t] = torch.where(mask[t], state, 0)
        counts.append(torch.zeros(len(say), device=v.device).index_add_(0, memory[mask], weight.expand_as(memory)[mask]))
        v = torch.where(mask, say[memory, v], 0)
    return counts


@torch.no_grad()
def tidy(tables, x, first_backwards):
    """Cells that none of the practice words reach hold leftovers. They get the entry that most other cells of
    their symbol have. That is the best guess for new words, and it keeps the font small: it only has to store
    what is unusual."""
    v, mask, stored = x.T.clone(), x.T != PAD, []
    v[~mask] = 0
    for i, (remember, say) in enumerate(tables):
        S, T, state = say.shape[1], len(v), torch.full((v.shape[1],), len(remember) - 1, device=v.device)
        reached = [torch.zeros(t.numel(), dtype=torch.bool, device=v.device) for t in (remember, say)]
        memory = torch.zeros_like(v)
        for t in (range(T - 1, -1, -1) if bool(i % 2) != first_backwards else range(T)):
            reached[0][(state * S + v[t])[mask[t]]] = True
            state = torch.where(mask[t], remember[state, v[t]], state)
            memory[t] = torch.where(mask[t], state, 0)
        reached[1][(memory * S + v)[mask]] = True
        v = torch.where(mask, say[memory, v], 0)
        for table, use in zip((remember, say), reached):
            use = use.view_as(table)
            votes = torch.zeros(int(table.max()) + 1, S, device=v.device).scatter_add_(0, table, use.float())
            usual = votes.argmax(0).expand_as(table)
            table[~use] = usual[~use]
            stored.append(f"{int((table != usual).sum())}/{int(use.sum())}")
    print("unusual cells / cells in use, per table:", *stored)


def main():
    saved = torch.load(ROOT / f"build/student_{sys.argv[1]}.pt", map_location=DEVICE)
    tables, first = [(r.long(), s.long()) for r, s in saved["tables"]], saved["backwards_first"]
    d = load()
    x, y, freq, split = (d[k].to(DEVICE) for k in ("x", "y", "freq", "split"))
    guess = run_tables(tables, x, first)
    print("before tidying:", score(guess[split == 1], y[split == 1]))
    tidy(tables, torch.load(ROOT / "build/lessons.pt", map_location=DEVICE)["x"], first)
    out, symbols = {"backwards": np.array([bool(i % 2) != first for i in range(len(tables))])}, torch.arange(PAD, device=DEVICE)
    for i, ((remember, say), count) in enumerate(zip(tables, usage(tables, x, freq + 1e-9, first))):
        alive, symbols = reachable(remember, say, symbols)
        order = alive[count[alive].argsort(descending=True)]
        print(f"layer {i}: {len(alive)}/{len(say)} memories can occur, {int((count[alive] > 1e-6).sum())} come up in everyday words")
        out |= {f"remember{i}": remember, f"say{i}": say, f"order{i}": order}
    np.savez_compressed(ROOT / "data/net.npz", **{k: v if isinstance(v, np.ndarray) else v.cpu().numpy().astype(np.uint16) for k, v in out.items()})
    print("wrote data/net.npz,", (ROOT / "data/net.npz").stat().st_size // 1000, "KB")

    guess, common = run_tables(tables, x, first), freq > 0
    report = {"new words (tune)": score(guess[split == 1], y[split == 1]), "everyday": score(guess[common], y[common], freq[common])}
    if "--test" in sys.argv:
        report["new words (test)"] = score(guess[split == 2], y[split == 2])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
