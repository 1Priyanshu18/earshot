import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from earshot.audio import phone_channel
from earshot.voice import WINDOW, fit_window, logits

SR = 16000


def voice_windows(x, hop_s):
    """The last 4 s of audio at every hop; early windows are tiled like short clips."""
    ends = range(hop_s * SR, len(x) + 1, hop_s * SR)
    times = [e // SR for e in ends]
    return times, np.stack([fit_window(x[max(0, e - WINDOW) : e]) for e in ends])


@torch.no_grad()
def voice_trace(model, x, device, hop_s, batch_size=32, amp=False):
    """Voice score every hop_s seconds of a 16 kHz call heard over the phone line."""
    times, windows = voice_windows(phone_channel(x), hop_s)
    model.eval()
    out = []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).to(device)
        with torch.autocast("cuda", enabled=amp):
            out.append(logits(model, xb)[:, 1].float().cpu().numpy())
    return times, np.concatenate(out)


def human_voice_trace(clips, dur_s, hop_s, rng):
    """Voice scores for a text-only call: one speaker's real clips played back to back.
    clips has columns group (speaker), duration_s and score."""
    speaker = rng.choice(sorted(clips["group"].unique()))
    own = clips[clips["group"] == speaker]
    own = own.iloc[rng.permutation(len(own))]
    total = own["duration_s"].sum()
    reps = int(np.ceil(dur_s / total))
    ends = np.concatenate([np.cumsum(own["duration_s"]) + k * total for k in range(reps)])
    scores = np.tile(own["score"].to_numpy(), reps)
    times = np.arange(hop_s, dur_s + 1e-9, hop_s)
    return times, scores[np.searchsorted(ends, times)]


def ticks(voice, intent):
    """One row per voice tick: the mean voice score so far and the latest intent score.
    voice: utt_id, t, voice; intent: utt_id, t, intent (with a t = 0 row per call)."""
    voice, intent = voice.astype({"t": float}), intent.astype({"t": float})
    df = pd.merge_asof(
        voice.sort_values("t"), intent.sort_values("t"), on="t", by="utt_id"
    ).sort_values(["utt_id", "t"], ignore_index=True)
    # one 4 s window is noisy (real voices sometimes look fake); evidence builds over the call
    df["voice"] = df.groupby("utt_id")["voice"].transform(lambda v: v.expanding().mean())
    return df


def features(df, interaction):
    p = df["intent"].clip(1e-4, 1 - 1e-4)
    cols = [df["voice"], np.log(p / (1 - p))]
    if interaction:
        cols.append(cols[0] * cols[1])
    return np.column_stack(cols)


def fit_fusion(df, labels, interaction):
    """Logistic-regression weights as plain numbers: {coef, intercept, interaction}."""
    # scam calls have far fewer ticks than 3-minute normal calls
    model = LogisticRegression(class_weight="balanced").fit(features(df, interaction), labels)
    coef = [round(float(c), 6) for c in model.coef_[0]]
    return {
        "coef": coef,
        "intercept": round(float(model.intercept_[0]), 6),
        "interaction": interaction,
    }


def fused_score(df, fusion):
    z = features(df, fusion["interaction"]) @ np.asarray(fusion["coef"]) + fusion["intercept"]
    return 1 / (1 + np.exp(-z))


def sustained(df, k):
    """The lowest score of the last k ticks: above a threshold only if all k ticks were."""
    return df.groupby("utt_id")["fused"].transform(lambda s: s.rolling(k, min_periods=k).min())


def pick_threshold(normal, max_false_alarm):
    """Lowest threshold at which at most this share of normal calls ever alert."""
    peaks = normal.groupby("utt_id")["fused"].max()
    return float(np.quantile(peaks, 1 - max_false_alarm, method="higher"))


def first_alert(df, threshold):
    """Seconds to the first fused score above threshold, per call (NaN = never)."""
    hits = df[df["fused"] > threshold].groupby("utt_id")["t"].min()
    return hits.reindex(pd.Index(df["utt_id"].unique(), name="utt_id"))


def summary(robo, normal, threshold):
    alert = first_alert(robo, threshold)
    return {
        "scams_caught": float(alert.notna().mean()),
        "median_s_to_alert": float(alert.median()),
        "false_alarms": float(first_alert(normal, threshold).notna().mean()),
    }
