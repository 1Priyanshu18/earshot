"""Train the intent models on BothBosu and score VAL (or TEST) after 25 / 50 / 100% of each call.

uv run python scripts/train_intent.py   (needs data/transcripts/robocall_VAL.jsonl)
The transformers are slow to train on CPU: train each on Kaggle with --train-only NAME,
put the weights in runs/intent/NAME, then score everything here.
"""

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import torch
import yaml

from earshot import intent
from earshot.data import read_manifest
from earshot.utils import load_config, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--out", default="runs/intent")
ap.add_argument("--train-only", metavar="NAME", help="train one transformer, no scoring")
ap.add_argument("--split", default="VAL", choices=["VAL", "TEST"])
ap.add_argument("--weights", default="runs/intent", help="trained transformers, one per folder")
ap.add_argument("--results", default="results")
args = ap.parse_args()

cfg = load_config("configs/intent.yaml")
fracs, max_s = cfg["fractions"], cfg["max_seconds"]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / "run.yaml").write_text(yaml.safe_dump({"seed": cfg["seed"], "git_sha": sha, "config": cfg}))
set_seed(cfg["seed"])

# synthetic dialogues: casual chats vs scams, and legitimate business calls vs scams
synthetic = {"bothbosu": "conversation", "bothbosu_agents": "dialogue"}
x_train, y_train = [], []
for name, column in synthetic.items():
    train = read_manifest(f"manifests/{name}.csv").query("split == 'TRAIN'")
    texts = intent.synthetic_texts(train, args.root, column)
    x_train += [intent.first_words(t, f) for f in fracs for t in texts]
    y_train += (train["label"] == "scam").astype(int).tolist() * len(fracs)

if args.train_only:
    tcfg = cfg["transformers"][args.train_only]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = intent.TextClassifier(tcfg["name"], tcfg["max_len"], device)
    clf.fit(x_train, y_train, tcfg["epochs"], tcfg["batch_size"], tcfg["lr"], cfg["seed"])
    clf.model.save_pretrained(out / args.train_only)
    clf.tok.save_pretrained(out / args.train_only)
    raise SystemExit

# TEST is read once, in Phase 4; the synthetic sets have no TEST split
split = args.split
rows = []
for name, column in synthetic.items():
    part = read_manifest(f"manifests/{name}.csv").query("split == @split")
    if part.empty:
        continue
    texts = intent.synthetic_texts(part, args.root, column)
    for utt, label, text in zip(part["utt_id"], part["label"], texts, strict=True):
        rows += [(utt, name, label, f, intent.first_words(text, f)) for f in fracs]
robo = read_manifest("manifests/robocall.csv").query("split == @split")
heard = intent.read_transcripts(Path(args.root) / f"transcripts/robocall_{split}.jsonl")
for utt, dur in zip(robo["utt_id"], robo["duration_s"], strict=True):
    rows += [(utt, "robocall", "scam", f, intent.heard_by(heard[utt], f * dur)) for f in fracs]
cc = read_manifest("manifests/callcenter_en.csv").query("split == @split")
for utt, path, dur in zip(cc["utt_id"], cc["path"], cc["duration_s"], strict=True):
    words = intent.callcenter_words(Path(args.root) / path, max_s)
    dur = min(dur, max_s)
    rows += [(utt, "callcenter_en", "normal", f, intent.heard_by(words, f * dur)) for f in fracs]
ev = pd.DataFrame(rows, columns=["utt_id", "dataset", "label", "frac", "text"])

tfidf = intent.build_tfidf(cfg["tfidf"]).fit(x_train, y_train)
ev["tfidf"] = tfidf.predict_proba(ev["text"])[:, 1]
for name, tcfg in cfg["transformers"].items():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = intent.TextClassifier(str(Path(args.weights) / name), tcfg["max_len"], device)
    ev[name] = clf.predict_proba(ev["text"].tolist())

models = ["tfidf", *cfg["transformers"]]
scores = ev.melt(["utt_id", "dataset", "label", "frac"], models, "model", "score")
Path(args.results).mkdir(exist_ok=True)
scores.round(4).to_csv(Path(args.results) / f"intent_{split.lower()}.csv", index=False)

# synthetic and real are reported separately, never averaged
scores["set"] = scores["dataset"].map(lambda d: d if d in synthetic else "real")
scores["y"] = (scores["label"] == "scam").astype(int)
for (s, m, f), g in scores.groupby(["set", "model", "frac"], sort=False):
    r = intent.metrics(g["score"], g["y"])
    print(f"{s:15} {m:10} {f:4.0%}  AUROC {r['auroc']:.3f}  F1 {r['f1']:.3f}")
