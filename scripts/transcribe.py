"""Transcribe robocalls through the phone channel once, keeping word timestamps.

uv run python scripts/transcribe.py VAL
"""

import argparse
import json
from pathlib import Path

from earshot.asr import load_whisper, transcribe
from earshot.data import read_manifest
from earshot.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("split", choices=["VAL", "TEST"])
ap.add_argument("--root", default="data")
ap.add_argument("--out", default="data/transcripts")
args = ap.parse_args()

cfg = load_config("configs/intent.yaml")
calls = read_manifest("manifests/robocall.csv").query("split == @args.split")
model = load_whisper(cfg["whisper"])
out = Path(args.out) / f"robocall_{args.split}.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for i, (utt, path) in enumerate(zip(calls["utt_id"], calls["path"], strict=True), 1):
        words = transcribe(model, Path(args.root) / path)
        f.write(json.dumps({"utt_id": utt, "words": words}) + "\n")
        if i % 25 == 0:
            print(f"{i}/{len(calls)}", flush=True)
print(f"wrote {out}")
