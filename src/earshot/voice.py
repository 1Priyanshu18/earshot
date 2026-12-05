import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from earshot import aasist
from earshot.audio import phone_channel, read_audio

WINDOW = 64000  # 4 s at 16 kHz


def fit_window(x, start=0, n=WINDOW):
    """Tile clips shorter than n, then take n samples from start."""
    if len(x) < n:
        x = np.tile(x, n // len(x) + 1)
    return x[start : start + n]


class VoiceClips(Dataset):
    """4 s windows with label 1 = bona fide. Training takes random crops; phone_p is the
    chance a window goes through the phone channel (1.0 at test time means always)."""

    def __init__(self, df, root, train=False, phone_p=0.0):
        self.paths = [Path(root) / p for p in df["path"]]
        self.labels = (df["label"] == "bonafide").astype(int).tolist()
        self.train, self.phone_p = train, phone_p

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x, _ = read_audio(self.paths[i])
        # torch RNG, not numpy: DataLoader seeds it differently in every worker
        start = 0
        if self.train and len(x) > WINDOW:
            start = torch.randint(len(x) - WINDOW + 1, ()).item()
        x = fit_window(x, start)
        if torch.rand(()).item() < self.phone_p:
            x = phone_channel(x)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), self.labels[i]


def build_model(name, arch=None):
    if name.startswith("xlsr"):
        from earshot.nes2net import XLSRNes2NetX

        return XLSRNes2NetX()
    return aasist.Model(arch)


def logits(model, x):
    out = model(x)
    return out[1] if isinstance(out, tuple) else out  # AASIST returns (embedding, logits)


def eer(scores, labels):
    """Equal error rate; labels 1 = bona fide, higher score = more bona fide."""
    labels = np.asarray(labels)[np.argsort(scores)]
    miss = np.cumsum(labels) / labels.sum()
    false_accept = 1 - np.cumsum(1 - labels) / (1 - labels).sum()
    i = np.argmin(np.abs(miss - false_accept))
    return float((miss[i] + false_accept[i]) / 2)


@torch.no_grad()
def score(model, loader, device, amp=False):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", enabled=amp):
            out.append(logits(model, x.to(device))[:, 1].float().cpu())
    return torch.cat(out).numpy()


def train(model, train_set, val_set, cfg, out_dir, device):
    """Train with weighted cross-entropy and a cosine LR; keep the epoch with the best VAL EER."""
    loader = DataLoader(train_set, cfg["batch_size"], shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_set, cfg["batch_size"] * 2, num_workers=4)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(loader)
    lr_min = cfg.get("lr_min", cfg["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (lr_min + (cfg["lr"] - lr_min) * (1 + math.cos(math.pi * s / steps)) / 2) / cfg["lr"]
        ),
    )
    # ASVspoof has ~9 spoof clips per bona fide one
    weight = torch.tensor([0.1, 0.9], device=device)
    amp = cfg.get("amp", False)
    scaler = torch.amp.GradScaler(enabled=amp)
    best = 1.0
    with open(Path(out_dir) / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_eer"])
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total = 0.0
            for x, y in loader:
                with torch.autocast("cuda", enabled=amp):
                    loss = F.cross_entropy(logits(model, x.to(device)), y.to(device), weight)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
            val_eer = eer(score(model, val_loader, device, amp), val_set.labels)
            log.writerow([epoch, round(total / len(loader), 5), round(val_eer, 5)])
            f.flush()
            print(f"epoch {epoch}: loss {total / len(loader):.4f}, VAL EER {val_eer:.2%}")
            if val_eer < best:
                best = val_eer
                torch.save(model.state_dict(), Path(out_dir) / "best.pt")
    model.load_state_dict(torch.load(Path(out_dir) / "best.pt", map_location=device))
    return best
