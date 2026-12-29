"""The small model that goes into the font.

A font can only swap one glyph for another, so this net may only pass around whole symbols. Each layer
reads the word letter by letter and remembers what it saw in a few on/off neurons: 9 neurons make 512
possible memories. That makes a layer fully describable by two tables:

    my memory  = remember[memory of the letter before me][my symbol]
    new symbol = say[my memory][my symbol]

Layers alternate direction (left to right, right to left, ...). The last one says the answer.

The neurons are on/off from the first step. Starting smooth and hardening them later was much worse: the net
hides fine-grained values in smooth neurons and loses them all when they snap. After training, the net is
written out as plain tables, which train/polish.py then improves a lot.

    python train/student.py NAME        (build/lessons.pt -> build/student_NAME.pt)
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, IS_STRONG, LABELS, LETTERS, PAD, ROOT, load, score, simplify

N_LABELS = len(LABELS)


def every_code(bits: int, device=DEVICE) -> torch.Tensor:
    """(2**bits, bits) all on/off patterns as +1/-1; row k is code k."""
    return (torch.arange(2 ** bits, device=device)[:, None] >> torch.arange(bits, device=device) & 1).float() * 2 - 1


def snap(x, noise=0.0):
    """Makes neurons on (+1) or off (-1). Gradients see a smooth version, because a switch has none.

    Inputs are scaled to size 1 so that no neuron gets stuck, and noise keeps the net from relying on
    neurons that are almost undecided.
    """
    x = x / x.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    soft = torch.tanh(x + noise)
    return soft + (torch.sign(soft) - soft).detach()


class Think(nn.Module):
    """A small residual net: the function whose every possible answer ends up as a table in the font."""

    def __init__(self, width: int, outputs: int):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                                  nn.Linear(2 * width, width)) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, h):
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


class Layer(nn.Module):
    """memory = remember[previous letter's memory][my symbol];  new symbol = say[my memory][my symbol]"""

    def __init__(self, inputs: int, memory_bits: int, outputs: int, width: int):
        super().__init__()
        self.bits = memory_bits
        self.see, self.recall = nn.Linear(inputs, width), nn.Linear(memory_bits, width, bias=False)
        self.start = nn.Parameter(torch.zeros(width))
        self.remember = Think(width, memory_bits)
        self.see2, self.recall2 = nn.Linear(inputs, width), nn.Linear(memory_bits, width, bias=False)
        self.say = Think(width, outputs)

    def forward(self, seq, noise):
        """seq: (letters, words, inputs) -> memories (letters, words, bits) and raw outputs"""
        seen, state, memory = self.see(seq), self.start.expand(seq.shape[1], -1), []
        shake = noise * torch.randn(*seq.shape[:2], self.bits, device=seq.device)
        for t in range(seq.shape[0]):
            memory.append(snap(self.remember(state + seen[t]), shake[t]))
            state = self.recall(memory[-1])
        memory = torch.stack(memory)
        return memory, self.say(self.recall2(memory) + self.see2(seq))

    @torch.no_grad()
    def tables(self, inputs: torch.Tensor, final: bool):
        """remember: (memories + 1, inputs), last row starts a word.  say: (memories, inputs)"""
        codes, number = every_code(self.bits, inputs.device), lambda x: ((x > 0) * 2 ** torch.arange(x.shape[-1], device=x.device)).sum(-1)
        states = torch.cat([self.recall(codes), self.start[None]])
        remember = torch.stack([number(self.remember(m + self.see(inputs))) for m in states])
        said = [self.say(m + self.see2(inputs)) for m in self.recall2(codes)]
        return remember, torch.stack([o.argmax(-1) if final else number(o) for o in said])


class Student(nn.Module):
    def __init__(self, memory: list[int], symbols: list[int], width: int = 256, first_backwards: bool = False):
        super().__init__()
        self.first_backwards, self.symbols = first_backwards, symbols
        self.layers = nn.ModuleList(Layer(i, m, o, width) for i, m, o in zip([len(LETTERS), *symbols], memory, [*symbols, N_LABELS]))
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(b, 2 * width), nn.GELU(), nn.Linear(2 * width, N_LABELS)) for b in symbols)

    def forward(self, x, noise=0.0):
        """x: (words, letters), padded at the end. Returns one guess per layer and how busy the neurons are."""
        T = x.shape[1]
        length = (x != PAD).sum(1)
        flip = ((length - 1 - torch.arange(T, device=x.device)[:, None]) % T)[..., None]  # reverses each word in place
        seq = F.one_hot(x.T.clamp(max=len(LETTERS) - 1), len(LETTERS)).float()
        live = (x != PAD).T[..., None]
        guesses, balance = [], 0.0
        for i, layer in enumerate(self.layers):
            turn = bool(i % 2) != self.first_backwards
            if turn:
                seq = seq.gather(0, flip.expand_as(seq))
            memory, said = layer(seq, noise)
            if turn:
                memory, said = memory.gather(0, flip.expand_as(memory)), said.gather(0, flip.expand_as(said))
            busy = [memory]
            if i < len(self.heads):
                seq = snap(said, noise * torch.randn_like(said))
                busy.append(seq)
                said = self.heads[i](seq)
            guesses.append(said.transpose(0, 1))
            for n in busy:
                balance = balance + (1 - ((n * live).sum((0, 1)) / live.sum()).square().mean()) / (2 * len(self.layers) - 1)
        return guesses, balance

    @torch.no_grad()
    def tables(self):
        out, inputs = [], torch.eye(len(LETTERS), device=DEVICE)
        for i, layer in enumerate(self.layers):
            final = i == len(self.layers) - 1
            out.append(layer.tables(inputs, final))
            inputs = None if final else every_code(self.symbols[i])
        return out


@torch.no_grad()
def run_tables(tables, x, first_backwards=False):
    """Runs the exported tables alone. This is exactly what the font does. Returns one label per letter."""
    v, mask = x.T.clone(), x.T != PAD
    v[~mask] = 0
    for i, (remember, say) in enumerate(tables):
        T, state = len(v), torch.full((v.shape[1],), len(remember) - 1, device=v.device)
        memory = torch.zeros_like(v)
        for t in (range(T - 1, -1, -1) if bool(i % 2) != first_backwards else range(T)):
            state = torch.where(mask[t], remember[state, v[t]], state)
            memory[t] = torch.where(mask[t], state, 0)
        v = torch.where(mask, say[memory, v], 0)
    return v.T


def make_up_words(real: list[str], count: int, rng) -> list[str]:
    """Letter-chain gibberish plus typo'd real words, so the net sees spellings no dictionary has."""
    chain: dict[str, list[str]] = {}
    for w in real:
        s = "^^^" + w + "$"
        for i in range(3, len(s)):
            chain.setdefault(s[i - 3:i], []).append(s[i])
    out = []
    while len(out) < count // 2:
        s = "^^^"
        while not s.endswith("$") and len(s) < 18:
            options = chain[s[-3:]]
            s += options[rng.integers(len(options))]
        w = s[3:].rstrip("$")
        if len(w) > 1:
            out.append(w)
    while len(out) < count:
        w, i = real[rng.integers(len(real))], int(rng.integers(20))
        i, c, kind = i % len(w), LETTERS[rng.integers(26)], rng.integers(4)
        w = [w[:i] + c + w[i + 1:], w[:i] + w[i + 1:], w[:i] + c + w[i:], w[:i] + w[i] * 2 + w[i:]][kind]
        if 2 <= len(w) <= 18:
            out.append(w)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--memory", default="10,9,9,9", help="memory neurons per layer")
    a.add_argument("--symbols", default="9,9,9", help="neurons in the symbols passed between layers")
    a.add_argument("--minutes", type=float, default=1.3)
    a.add_argument("--letters", type=int, default=36000, help="letters per batch")
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--width", type=int, default=256)
    a.add_argument("--backwards-first", action="store_true")
    a.add_argument("--noise", type=float, default=0.5, help="shakes the neurons, less and less over the run")
    a.add_argument("--balance", type=float, default=0.05)
    a.add_argument("--early-guesses", type=float, default=0.3)
    a.add_argument("--vowels", type=float, default=1.5, help="how much more a stressed vowel counts than other letters")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--every", type=int, default=300)
    args = a.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    d = load()
    z = torch.load(ROOT / "build/lessons.pt", map_location=DEVICE)
    x, pick, length = z["x"], z["pick"], z["length"]
    y, soft = simplify(x, z["y"], z["soft"])
    del z
    dx, dy, split, freq = d["x"].to(DEVICE), d["y"].to(DEVICE), d["split"].to(DEVICE), d["freq"].to(DEVICE)
    tune, common, strong = split == 1, freq > 0, IS_STRONG.to(DEVICE)

    def grade(tables):
        new, daily = run_tables(tables, dx[tune], args.backwards_first), run_tables(tables, dx[common], args.backwards_first)
        return {"new words": score(new, dy[tune]), "everyday": score(daily, dy[common], freq[common]),
                "25k common": score(daily, dy[common])}

    memory, symbols = [[int(b) for b in v.split(",")] for v in (args.memory, args.symbols)]
    net = Student(memory, symbols, args.width, args.backwards_first).to(DEVICE)
    rate, noise = (torch.tensor(0.0, device=DEVICE) for _ in range(2))
    opt = torch.optim.AdamW(net.parameters(), rate, betas=(0.9, 0.98), weight_decay=0.01, fused=True, capturable=True)

    def learn(bx, by, bs):
        live = bx != PAD
        with torch.autocast(DEVICE, torch.bfloat16, cache_enabled=False):
            guesses, balance = net(bx, noise)
        target = bs / bs.sum(-1, keepdim=True).clamp_min(1e-6)
        known = ((by >= 0) & live)[..., None]
        target = torch.where(known, 0.35 * target + 0.65 * F.one_hot(by.clamp(min=0), N_LABELS), target)
        weight = live * (1 + (args.vowels - 1) * (target * strong).sum(-1))  # the vowels that rhyme matter most
        parts = [-(target * F.log_softmax(g.float(), -1)).sum(-1).mul(weight).sum() / weight.sum() for g in guesses]
        opt.zero_grad(set_to_none=True)
        (parts[-1] + args.early_guesses * sum(parts[:-1]) - args.balance * balance).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return parts[-1].detach()

    # Words are grouped by length. For each length the whole training step is recorded once as a CUDA
    # graph and then replayed, which skips the Python cost of stepping through every letter.
    ends = [5, 7, 9, 12, 20]
    buckets = [((length > lo) & (length <= hi)).nonzero()[:, 0] for lo, hi in zip([0, *ends], ends)]
    share = torch.stack([pick[b].sum() for b in buckets]); share = (share / share.sum()).cpu().numpy()
    odds = [pick[b].double().cumsum(0) for b in buckets]

    def draw(b, count):
        at = torch.searchsorted(odds[b], torch.rand(count, device=DEVICE, dtype=torch.float64) * odds[b][-1])
        return buckets[b][at.clamp(max=len(buckets[b]) - 1)]

    recorded, pool = [], torch.cuda.graph_pool_handle()
    for b in reversed(range(len(ends))):
        idx, T = draw(b, args.letters // ends[b]), ends[b]
        batch = x[idx, :T].clone(), y[idx, :T].clone(), soft[idx, :T].float()
        for _ in range(2):
            learn(*batch)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            loss = learn(*batch)
        recorded.append((graph, batch, loss))
    recorded.reverse()

    start, step = time.time(), 0
    while (progress := (time.time() - start) / (60 * args.minutes)) < 1:
        rate.fill_(args.lr * min(1, step / 300) * (0.5 + 0.5 * np.cos(np.pi * progress)) + 1e-5)
        noise.fill_(args.noise * (1 - progress))
        b = rng.choice(len(ends), p=share)
        graph, (bx, by, bs), loss = recorded[b]
        idx = draw(b, len(bx))
        bx.copy_(x[idx, :ends[b]]); by.copy_(y[idx, :ends[b]]); bs.copy_(soft[idx, :ends[b]])
        graph.replay(); step += 1
        if step % args.every == 0:
            shown, r = loss.item(), grade(net.tables())
            print(f"{args.name} {step} {time.time() - start:.0f}s loss {shown:.3f} "
                  f"new {r['new words']} | everyday {r['everyday']}", flush=True)
    result = grade(net.tables())
    tables = [(r.cpu(), o.cpu()) for r, o in net.tables()]
    torch.save({"net": net.state_dict(), "tables": tables, "backwards_first": args.backwards_first,
                "memory": memory, "symbols": symbols, "result": result}, ROOT / f"build/student_{args.name}.pt")
    print("FINAL", args.name, f"{step} steps, {sum(r.numel() + o.numel() for r, o in tables) / 1e3:.0f}k cells,",
          f"peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
