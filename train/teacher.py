"""The big model: an ordinary recurrent net that is far too large for a font. It teaches the small one."""
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, LABELS, PAD, ROOT, load, score


class Teacher(nn.Module):
    def __init__(self, width=512, layers=3, drop=0.35):
        super().__init__()
        self.emb = nn.Embedding(PAD + 1, 128)
        self.rnn = nn.LSTM(128, width, layers, bidirectional=True, batch_first=True, dropout=drop)
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * width, 256), nn.GELU(), nn.Linear(256, len(LABELS)))

    def forward(self, x):
        n = (x != PAD).sum(1).cpu()
        h = nn.utils.rnn.pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.rnn(h)[0], batch_first=True, total_length=x.shape[1])
        return self.out(h)


def main(seed: int, epochs: int = 24, batch: int = 1536):
    torch.manual_seed(seed)
    d = load()
    x, y, split = d["x"].to(DEVICE), d["y"].to(DEVICE), d["split"]
    train, tune = (split == 0).nonzero()[:, 0].to(DEVICE), (split == 1).nonzero()[:, 0].to(DEVICE)
    weight = (1 + (d["freq"] / 1e-6).clamp(max=1e4).sqrt() / 10).to(DEVICE)
    net = Teacher().to(DEVICE)
    steps = epochs * (len(train) // batch)
    opt = torch.optim.AdamW(net.parameters(), 2.5e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=steps, pct_start=0.15)
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        for idx in train[torch.randperm(len(train), device=DEVICE)][:steps // epochs * batch].split(batch):
            with torch.autocast(DEVICE, torch.bfloat16):
                logits = net(x[idx])
            loss = F.cross_entropy(logits.float().transpose(1, 2), y[idx], ignore_index=-1, label_smoothing=0.05, reduction="none")
            loss = (loss.sum(1) * weight[idx]).sum() / ((y[idx] >= 0).sum(1) * weight[idx]).sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        if epoch % 6 == 5 or epoch == epochs - 1:
            net.eval()
            with torch.no_grad():
                print(f"seed {seed} epoch {epoch + 1} {time.time() - t0:.0f}s tune", score(net(x[tune]).argmax(-1), y[tune]), flush=True)
    (ROOT / "build").mkdir(exist_ok=True)
    torch.save(net.state_dict(), ROOT / f"build/teacher{seed}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]))
