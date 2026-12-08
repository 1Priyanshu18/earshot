"""Voice score every second of each robocall, as heard over the phone line (T4).

python scripts/stream_voice.py VAL --root data
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from earshot import voice
from earshot.audio import read_audio
from earshot.data import download, read_manifest
from earshot.nes2net import from_fairseq
from earshot.stream import voice_trace
from earshot.utils import load_config, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("split", choices=["VAL", "TEST"])
ap.add_argument("--root", default="data")
ap.add_argument("--results", default="results")
args = ap.parse_args()

cfg = load_config("configs/stream.yaml")
mcfg = load_config("configs/voice.yaml")["models"][cfg["voice_model"]]
set_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
model = voice.build_model(cfg["voice_model"]).to(device)
state = torch.load(download(mcfg["weights"], "runs/weights/xlsr_nes2net.pth"), map_location=device)
model.load_state_dict(from_fairseq(state))

calls = read_manifest("manifests/robocall.csv").query("split == @args.split")
rows = []
for i, (utt, path) in enumerate(zip(calls["utt_id"], calls["path"], strict=True), 1):
    x, _ = read_audio(Path(args.root) / path)
    times, scores = voice_trace(model, x, device, cfg["voice_hop_s"], amp=device == "cuda")
    rows.append(pd.DataFrame({"utt_id": utt, "t": times, "voice": scores}))
    if i % 50 == 0:
        print(f"{i}/{len(calls)}", flush=True)
out = Path(args.results) / f"stream_voice_robocall_{args.split.lower()}.csv"
pd.concat(rows).round(4).to_csv(out, index=False)
print(f"wrote {out}")
