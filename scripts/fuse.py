"""Fuse voice and intent per second, pick the alert threshold on VAL, report live detection.

uv run python scripts/fuse.py VAL    fits fusion + thresholds, writes runs/fusion/fusion.yaml
uv run python scripts/fuse.py TEST   applies the locked weights and thresholds once (Phase 4)
Baselines (intent only, voice only) and a two-ticks-in-a-row alert rule are reported too.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from earshot import stream
from earshot.data import read_manifest
from earshot.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("split", choices=["VAL", "TEST"])
ap.add_argument("--results", default="results")
args = ap.parse_args()

cfg = load_config("configs/stream.yaml")
split, res = args.split.lower(), Path(args.results)
fusion_path = Path("runs/fusion/fusion.yaml")

# normal calls are text only: their voice is one In-the-Wild speaker's real clips
itw = read_manifest("manifests/in_the_wild.csv").query("split == @args.split")
clip_scores = pd.read_csv(res / f"voice_{cfg['voice_model']}_pretrained_{split}.csv")
human = itw[itw["label"] == "bonafide"].merge(
    clip_scores[clip_scores["channel"] == "phone"], on="utt_id"
)
human = human.astype({"duration_s": float})
cc = read_manifest("manifests/callcenter_en.csv").query("split == @args.split")
rng = np.random.default_rng(cfg["seed"])
normal_voice = []
for utt, dur in zip(cc["utt_id"], cc["duration_s"].astype(float), strict=True):
    dur = min(dur, cfg["max_seconds"])
    times, scores = stream.human_voice_trace(human, dur, cfg["voice_hop_s"], rng)
    normal_voice.append(pd.DataFrame({"utt_id": utt, "t": times, "voice": scores}))

intent = pd.read_csv(res / f"stream_intent_{split}.csv")
robo = stream.ticks(
    pd.read_csv(res / f"stream_voice_robocall_{split}.csv"),
    intent.loc[intent["dataset"] == "robocall", ["utt_id", "t", "intent"]],
)
normal = stream.ticks(
    pd.concat(normal_voice),
    intent.loc[intent["dataset"] == "callcenter_en", ["utt_id", "t", "intent"]],
)


def scores(df, variant, weights):
    if variant == "intent only":
        return df["intent"].to_numpy()
    if variant == "voice only":
        return -df["voice"].to_numpy()  # the voice model's score is higher for human speech
    return stream.fused_score(df, weights[variant])


variants = ["intent only", "voice only", "fusion", "fusion + voice x intent"]
if args.split == "VAL":
    both = pd.concat([robo, normal])
    labels = np.r_[np.ones(len(robo)), np.zeros(len(normal))]
    weights = {
        "fusion": stream.fit_fusion(both, labels, interaction=False),
        "fusion + voice x intent": stream.fit_fusion(both, labels, interaction=True),
    }
    thresholds = {}
else:
    locked = yaml.safe_load(fusion_path.read_text())
    weights, thresholds = locked["weights"], locked["thresholds"]

rows = []
for variant in variants:
    for k in [1, 2]:  # alert on one tick above threshold, or two in a row
        for df in (robo, normal):
            df["fused"] = scores(df, variant, weights)
            df["fused"] = stream.sustained(df, k)
        key = f"{variant} | {k}"
        if args.split == "VAL":
            thresholds[key] = stream.pick_threshold(normal, cfg["max_false_alarm"])
        rows.append(
            {"variant": variant, "alert_ticks": k, **stream.summary(robo, normal, thresholds[key])}
        )
table = pd.DataFrame(rows)
print(f"{args.split} (threshold from VAL, at most {cfg['max_false_alarm']:.0%} false alarms)")
print(table.round(3).to_string(index=False))
table.round(4).to_csv(res / f"live_{split}.csv", index=False)

if args.split == "VAL":
    fusion_path.parent.mkdir(parents=True, exist_ok=True)
    locked = {"weights": weights, "thresholds": thresholds, "config": cfg}
    fusion_path.write_text(yaml.safe_dump(locked, sort_keys=False))

# the live setting, for the alert times and the figure
live = f"{cfg['live_variant']} | {cfg['alert_ticks']}"
alerts = []
for name, df in [("robocall", robo), ("callcenter_en", normal)]:
    df["fused"] = scores(df, cfg["live_variant"], weights)
    df["fused"] = stream.sustained(df, cfg["alert_ticks"])
    first = stream.first_alert(df, thresholds[live]).rename("first_alert_s")
    alerts.append(first.reset_index().assign(dataset=name))
pd.concat(alerts).to_csv(res / f"alerts_{split}.csv", index=False)
robo.round(4).to_csv(res / f"stream_robocall_{split}.csv", index=False)  # for the figure
print(f"wrote {res / f'live_{split}.csv'}, {res / f'alerts_{split}.csv'}")
