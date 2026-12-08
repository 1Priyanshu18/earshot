"""Voice, intent and fused score over time for one TEST robocall (the median-length one).

uv run python scripts/plot_stream.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from earshot.utils import load_config

cfg = load_config("configs/stream.yaml")
locked = yaml.safe_load(open("runs/fusion/fusion.yaml"))
threshold = locked["thresholds"][f"{cfg['live_variant']} | {cfg['alert_ticks']}"]

df = pd.read_csv("results/stream_robocall_test.csv")
alerts = pd.read_csv("results/alerts_test.csv").set_index("utt_id")["first_alert_s"]
length = df.groupby("utt_id")["t"].max().sort_values()
utt = length.index[len(length) // 2]  # not hand-picked: the call of median length
call = df[df["utt_id"] == utt]

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.5))
top.plot(call["t"], call["voice"], color="tab:purple")
top.axhline(0, color="grey", lw=0.8, ls=":")
top.set_ylabel("voice score\n(mean so far)")
top.set_title("A TEST robocall replayed live (higher voice score = more human)")
bottom.plot(call["t"], call["intent"], color="tab:orange", label="intent (latest transcript)")
bottom.plot(call["t"], call["fused"], color="tab:blue", label="fused")
bottom.axhline(threshold, color="tab:red", lw=0.8, ls="--", label="alert threshold (VAL)")
bottom.axvline(alerts[utt], color="tab:red", lw=1.5, label=f"alert at {alerts[utt]:.0f} s")
bottom.set_ylim(0, 1.05)
bottom.set_xlabel("seconds into the call")
bottom.set_ylabel("score")
bottom.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig("results/stream_example_test.png", dpi=150)
print(f"{utt}: alert at {alerts[utt]} s, wrote results/stream_example_test.png")
