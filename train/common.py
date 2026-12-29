"""Shared data loading, the train/test split and the scores."""
import json
import re
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "data/labels.json").read_text())
LETTERS, LABELS = META["letters"], META["labels"]
PAD = len(LETTERS)
MAX_LEN = 20
DEVICE = "cuda"

IS_NUCLEUS = torch.tensor([l.startswith("N_") for l in LABELS])
IS_STRONG = torch.tensor([l.startswith("N_") and l[-1] in "1w" for l in LABELS])
IS_CODA = torch.tensor([l.startswith("C_") for l in LABELS])
VOWEL_OF = torch.tensor([META["vowels"].index(l[2:-1]) if l.startswith("N_") else -1 for l in LABELS])
PLAIN, MORE = LABELS.index("O"), LABELS.index("+")


def shown(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """What the font makes of these labels: unstressed vowels and whatever hangs off them stay plain."""
    strong, coda = IS_STRONG.to(labels.device), IS_CODA.to(labels.device)
    inside = closed = torch.zeros(len(labels), dtype=torch.bool, device=labels.device)
    out = labels.clone()
    for t in range(labels.shape[1]):
        now = labels[:, t].clamp(min=0)
        starts = strong[now] & mask[:, t]
        inside = starts | (inside & mask[:, t] & (coda[now] | (now == MORE)))
        closed, ends = closed & ~starts, coda[now] & inside
        out[:, t] = torch.where(mask[:, t], torch.where(inside, torch.where(ends & closed, MORE, now), PLAIN), labels[:, t])
        closed = closed | ends
    return out


def simplify(x: torch.Tensor, y: torch.Tensor, soft: torch.Tensor):
    """Turns labels and the teachers' probabilities into the ones that can be seen on screen."""
    mask, best = x != PAD, torch.where(y >= 0, y, soft.argmax(-1))
    see = shown(best, mask)
    hidden = [i for i, l in enumerate(LABELS) if IS_NUCLEUS[i] and not IS_STRONG[i]]
    soft = soft.clone()
    soft[..., PLAIN] += soft[..., hidden].sum(-1)
    soft[..., hidden] = 0
    tail = mask & (see == PLAIN) & (IS_CODA.to(x.device)[best] | (best == MORE))
    soft[tail] = 0
    soft[..., PLAIN][tail] = 1
    return torch.where(y >= 0, see, y), soft


def family(word: str) -> str:
    """Rough stem, so "zorbing" and "zorbs" always land on the same side of the split."""
    stem = re.sub(r"('s|s'|')$", "", word)
    for _ in range(2):
        stem = re.sub(r"(ings?|ed|ers?|es|s|ly|y|e)$", "", stem) if len(stem) > 4 else stem
    return stem


def encode(words) -> torch.Tensor:
    out = torch.full((len(words), MAX_LEN), PAD, dtype=torch.long)
    for i, w in enumerate(words):
        out[i, :len(w)] = torch.tensor([LETTERS.index(c) for c in w])
    return out


def load():
    """Known words with labels plus a split. Only little-known words can be held out."""
    z = np.load(ROOT / "data/words.npz")
    words = z["words"].tolist()
    x = torch.from_numpy(z["x"]).long(); x[x < 0] = PAD
    y = torch.from_numpy(z["y"]).long()
    y = shown(y, y >= 0)
    freq, casual = torch.from_numpy(z["freq"]).float(), z["casual"].tolist()
    fam = [family(w) for w in words]
    often = torch.zeros(len(words), dtype=torch.bool)
    often[freq.topk(10_000).indices] = True  # the list of well-known words has no "I'm" or "wouldn't"
    common = {f for f, known, c in zip(fam, (often | torch.from_numpy(z["famous"])).tolist(), casual) if known and not c}
    bucket = [100 if f in common else zlib.crc32(f.encode()) % 100 for f in fam]
    split = [2 if b < 6 else 1 if b < 9 else 0 for b in bucket]  # 0 train, 1 tune, 2 test
    held_out = {f for f, s, c in zip(fam, split, casual) if s and not c}
    split = torch.tensor([s if not c else 3 if f in held_out else 0 for s, f, c in zip(split, fam, casual)])  # 3 unused
    freq[split == 3] = 0
    ok = [family(w) not in held_out for w in z["extra"].tolist()]
    extra = [w for w, k in zip(z["extra"].tolist(), ok) if k]
    return {"words": words, "x": x, "y": y, "freq": freq, "split": split, "extra": extra, "held_out": held_out,
            "extra_freq": torch.from_numpy(z["extra_freq"][np.array(ok)]).float()}


def last_rhyme(labels: torch.Tensor, mask: torch.Tensor):
    """Vowel and closing sound of the last stressed syllable: what decides an end rhyme."""
    N, T = labels.shape
    lab = labels.clamp(min=0)
    strong = IS_STRONG.to(labels.device)[lab] & mask
    pos = torch.arange(T, device=labels.device)
    last = torch.where(strong, pos, -1).max(1).values
    coda = IS_CODA.to(labels.device)[lab] & mask & (pos > last[:, None])
    stop = (IS_NUCLEUS.to(labels.device)[lab] | (lab == PLAIN)) & mask & (pos > last[:, None])
    first_coda = torch.where(coda, pos, T).min(1).values
    first_stop = torch.where(stop, pos, T).min(1).values
    rows = torch.arange(N, device=labels.device)
    vowel = torch.where(last >= 0, VOWEL_OF.to(labels.device)[lab[rows, last.clamp(min=0)]], -1)
    kind = torch.where((first_coda < first_stop) & (last >= 0), lab[rows, first_coda.clamp(max=T - 1)], -1)
    return vowel, kind


def score(pred: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None) -> dict:
    mask = y >= 0
    pred = shown(pred, mask)
    w = torch.ones(len(y), device=y.device) if weight is None else weight
    w = w / w.sum()
    right = (pred == y) | ~mask
    v1, k1 = last_rhyme(pred, mask)
    v2, k2 = last_rhyme(y, mask)
    pct = lambda ok: round(100 * float((ok.float() * w).sum()), 2)
    return {"letters": round(100 * float((right & mask).sum() / mask.sum()), 2), "word": pct(right.all(1)),
            "vowel": pct(v1 == v2), "rhyme": pct((v1 == v2) & (k1 == k2))}
