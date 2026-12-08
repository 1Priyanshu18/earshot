"""Intent score of the transcript so far, every 5 s of each robocall and normal call (T4).

python scripts/stream_intent.py VAL --root data --transcripts data/transcripts
    --weights runs/intent/modernbert
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from earshot import intent
from earshot.data import read_manifest
from earshot.utils import load_config, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("split", choices=["VAL", "TEST"])
ap.add_argument("--root", default="data", help="holds callcenter_en/")
ap.add_argument("--transcripts", default="data/transcripts")
ap.add_argument("--weights", default="runs/intent/modernbert")
ap.add_argument("--results", default="results")
args = ap.parse_args()

cfg = load_config("configs/stream.yaml")
tcfg = load_config("configs/intent.yaml")["transformers"][cfg["intent_model"]]
hop, max_s = cfg["intent_hop_s"], cfg["max_seconds"]
set_seed(cfg["seed"])

# t = 0 (nothing heard yet) gives every call an intent score before its first check
rows = []
robo = read_manifest("manifests/robocall.csv").query("split == @args.split")
heard = intent.read_transcripts(Path(args.transcripts) / f"robocall_{args.split}.jsonl")
for utt, dur in zip(robo["utt_id"], robo["duration_s"].astype(float), strict=True):
    rows += [(utt, "robocall", t, intent.heard_by(heard[utt], t)) for t in np.arange(0, dur, hop)]
cc = read_manifest("manifests/callcenter_en.csv").query("split == @args.split")
for utt, path, dur in zip(cc["utt_id"], cc["path"], cc["duration_s"].astype(float), strict=True):
    words = intent.callcenter_words(Path(args.root) / path, max_s)
    times = np.arange(0, min(dur, max_s), hop)
    rows += [(utt, "callcenter_en", t, intent.heard_by(words, t)) for t in times]
df = pd.DataFrame(rows, columns=["utt_id", "dataset", "t", "text"])
print(f"{len(df)} checks", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
clf = intent.TextClassifier(args.weights, tcfg["max_len"], device)
df["intent"] = clf.predict_proba(df["text"].tolist())
out = Path(args.results) / f"stream_intent_{args.split.lower()}.csv"
df.drop(columns="text").round(4).to_csv(out, index=False)
print(f"wrote {out}")
