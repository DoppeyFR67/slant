"""The three teachers answer every word once, so the student can train without them in memory.

Besides the dictionary this covers words with no known pronunciation (slang, names) and made-up ones.
"""
import torch

from common import DEVICE, PAD, ROOT, encode, family, load, score
from student import make_up_words
from teacher import Teacher

import numpy as np

MADE_UP = 800_000


@torch.no_grad()
def ask(nets, x, batch=4096):
    out = []
    for part in x.split(batch):
        out.append(sum(n(part.to(DEVICE)).softmax(-1) for n in nets).div(len(nets)).half())
    return torch.cat(out)


def main():
    d = load()
    nets = []
    for path in sorted((ROOT / "build").glob("teacher?.pt")):
        net = Teacher().to(DEVICE); net.load_state_dict(torch.load(path)); nets.append(net.eval())
    x, y = d["x"].to(DEVICE), d["y"].to(DEVICE)
    for name, part in [("tune", 1), ("test", 2)]:
        sel = d["split"].to(DEVICE) == part
        print(f"{len(nets)} teachers together on {name} words:", score(ask(nets, x[sel]).argmax(-1), y[sel]), flush=True)
    common = d["freq"].to(DEVICE) > 0
    print("everyday words:", score(ask(nets, x[common]).argmax(-1), y[common], d["freq"].to(DEVICE)[common]), flush=True)

    train = (d["split"] == 0)
    real = [w for w, t in zip(d["words"], train.tolist()) if t]
    made = [w for w in dict.fromkeys(make_up_words(real, MADE_UP, np.random.default_rng(5)))
            if family(w) not in d["held_out"]]
    unlabelled = encode(d["extra"] + made)
    lx = torch.cat([d["x"][train], unlabelled])
    ly = torch.cat([d["y"][train], torch.full_like(unlabelled, -1)])
    soft = torch.cat([ask(nets, part).cpu() for part in lx.split(100_000)])
    # How often each word is practised: common words more, but every part of the list gets its share.
    known, others = (d["freq"][train] + 3e-8).sqrt(), (d["extra_freq"] + 3e-8).sqrt()
    pick = torch.cat([known / known.sum() * 0.60, others / others.sum() * 0.20, torch.full((len(made),), 0.20 / len(made))])
    torch.save({"x": lx, "y": ly, "soft": soft, "pick": pick.float(), "length": (lx != PAD).sum(1)}, ROOT / "build/lessons.pt")
    print(f"{len(real)} dictionary words, {len(d['extra'])} without a pronunciation, {len(made)} made up; e.g.", made[:4], made[-4:])


if __name__ == "__main__":
    main()
