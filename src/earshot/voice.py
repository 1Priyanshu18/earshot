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
    """4 s windows with label 1 = bona fide. Training takes random crops."""

    def __init__(self, df, root, train=False):
        self.paths = [Path(root) / p for p in df["path"]]
        self.labels = (df["label"] == "bonafide").astype(int).tolist()
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x, _ = read_audio(self.paths[i])
        # torch RNG, not numpy: DataLoader seeds it differently in every worker
        start = 0
        if self.train and len(x) > WINDOW:
            start = torch.randint(len(x) - WINDOW + 1, ()).item()
        x = fit_window(x, start)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), self.labels[i]


class PhoneCollate:
    """Batch collate that sends each window through the phone channel with probability phone_p
    (1.0 = all). The picked windows go through ffmpeg as one stream: starting ffmpeg per clip
    was 15x slower."""

    def __init__(self, phone_p):
        self.phone_p = phone_p

    def __call__(self, batch):
        x = torch.stack([b[0] for b in batch])
        y = torch.tensor([b[1] for b in batch])
        pick = torch.rand(len(x)) < self.phone_p
        if pick.any():
            coded = phone_channel(x[pick].flatten().numpy())
            x[pick] = torch.from_numpy(coded.copy()).view(-1, x.shape[1])
        return x, y


def loader(clips, batch_size, phone_p=0.0, shuffle=False):
    return DataLoader(
        clips,
        batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=4,
        collate_fn=PhoneCollate(phone_p),
    )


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
    train_loader = loader(train_set, cfg["batch_size"], cfg["phone_p"], shuffle=True)
    val_loader = loader(val_set, cfg["batch_size"] * 2)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(train_loader)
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
            for x, y in train_loader:
                with torch.autocast("cuda", enabled=amp):
                    loss = F.cross_entropy(logits(model, x.to(device)), y.to(device), weight)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
            val_eer = eer(score(model, val_loader, device, amp), val_set.labels)
            log.writerow([epoch, round(total / len(train_loader), 5), round(val_eer, 5)])
            f.flush()
            print(f"epoch {epoch}: loss {total / len(train_loader):.4f}, VAL EER {val_eer:.2%}")
            if val_eer < best:
                best = val_eer
                torch.save(model.state_dict(), Path(out_dir) / "best.pt")
    model.load_state_dict(torch.load(Path(out_dir) / "best.pt", map_location=device))
    return best
