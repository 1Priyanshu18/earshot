"""Fuse voice and intent per second, pick the alert threshold on VAL, report live detection.

uv run python scripts/fuse.py VAL    fits fusion + threshold, writes runs/fusion/fusion.yaml
uv run python scripts/fuse.py TEST   applies the locked fusion once (Phase 4 evaluation)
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


def apply(fusion):
    robo["fused"] = stream.fused_score(robo, fusion)
    normal["fused"] = stream.fused_score(normal, fusion)
    r = stream.summary(robo, normal, fusion["threshold"])
    print(
        f"  scams caught {r['scams_caught']:.1%}, median {r['median_s_to_alert']:.0f} s "
        f"to alert, false alarms {r['false_alarms']:.1%}"
    )


if args.split == "VAL":
    both = pd.concat([robo, normal])
    labels = np.r_[np.ones(len(robo)), np.zeros(len(normal))]
    for interaction in [not cfg["interaction"], cfg["interaction"]]:  # configured one last, kept
        fusion = stream.fit_fusion(both, labels, interaction)
        normal["fused"] = stream.fused_score(normal, fusion)
        fusion["threshold"] = stream.pick_threshold(normal, cfg["max_false_alarm"])
        print(f"VAL {fusion}")
        apply(fusion)
    fusion_path.parent.mkdir(parents=True, exist_ok=True)
    fusion_path.write_text(yaml.safe_dump({**fusion, "config": cfg}, sort_keys=False))
else:
    fusion = yaml.safe_load(fusion_path.read_text())
    print("TEST")
    apply(fusion)

alerts = []
for name, df in [("robocall", robo), ("callcenter_en", normal)]:
    first = stream.first_alert(df, fusion["threshold"]).rename("first_alert_s")
    alerts.append(first.reset_index().assign(dataset=name))
pd.concat(alerts).to_csv(res / f"alerts_{split}.csv", index=False)
robo.round(4).to_csv(res / f"stream_robocall_{split}.csv", index=False)  # for the figure
print(f"wrote {res / f'alerts_{split}.csv'}")
