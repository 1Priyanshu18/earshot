"""Voice, intent and fused score over time for one TEST robocall (the median-length one).

uv run python scripts/plot_stream.py
"""

import pandas as pd
import yaml

from earshot.demo import plot_call, threshold

locked = yaml.safe_load(open("results/fusion.yaml"))
df = pd.read_csv("results/stream_robocall_test.csv")
alerts = pd.read_csv("results/alerts_test.csv").set_index("utt_id")["first_alert_s"]
length = df.groupby("utt_id")["t"].max().sort_values()
utt = length.index[len(length) // 2]  # not hand-picked: the call of median length
title = "A TEST robocall replayed live (higher voice score = more human)"
plot_call(df[df["utt_id"] == utt], threshold(locked), alerts[utt], title).savefig(
    "results/stream_example_test.png", dpi=150
)
print(f"{utt}: alert at {alerts[utt]} s, wrote results/stream_example_test.png")
