"""Replay one call as the live pipeline hears it, for the Gradio demo."""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2Config

from earshot import intent, stream
from earshot.asr import load_whisper, transcribe
from earshot.audio import read_audio, to_16k_mono
from earshot.data import download
from earshot.nes2net import XLSRNes2NetX, from_fairseq


def load_models(voice_url, intent_weights, whisper_size, max_len, device="cpu", cache="weights"):
    # the official checkpoint already holds XLS-R, so only its config is fetched
    ssl = Wav2Vec2Config.from_pretrained("facebook/wav2vec2-xls-r-300m", mask_time_prob=0.0)
    voice = XLSRNes2NetX(ssl)
    state = torch.load(download(voice_url, Path(cache) / "xlsr_nes2net.pth"), map_location="cpu")
    voice.load_state_dict(from_fairseq(state))
    return {
        "voice": voice.to(device),
        "intent": intent.TextClassifier(intent_weights, max_len, device),
        "whisper": load_whisper(whisper_size),
        "device": device,
    }


def threshold(locked):
    cfg = locked["config"]
    return locked["thresholds"][f"{cfg['live_variant']} | {cfg['alert_ticks']}"]


def listen(path, models, max_seconds):
    """The first max_seconds of a recording at 16 kHz and the words heard over the phone line."""
    with tempfile.TemporaryDirectory() as tmp:
        x, _ = read_audio(to_16k_mono(path, Path(tmp) / "call.wav"))
        x = x[: max_seconds * stream.SR]
        if len(x) < stream.SR:
            raise ValueError("the recording is shorter than one second")
        sf.write(Path(tmp) / "cut.wav", x, stream.SR)
        return x, transcribe(models["whisper"], Path(tmp) / "cut.wav")


def replay(x, words, models, locked):
    """Per-second voice, intent and fused scores and the first alert (s or None), computed
    exactly as in the Phase 4 evaluation."""
    cfg, device = locked["config"], models["device"]
    times, scores = stream.voice_trace(
        models["voice"], x, device, cfg["voice_hop_s"], amp=device == "cuda"
    )
    voice = pd.DataFrame({"utt_id": "call", "t": times, "voice": scores})
    checks = np.arange(0, len(x) / stream.SR, cfg["intent_hop_s"])
    probs = models["intent"].predict_proba([intent.heard_by(words, t) for t in checks])
    df = stream.ticks(voice, pd.DataFrame({"utt_id": "call", "t": checks, "intent": probs}))
    df["fused"] = stream.fused_score(df, locked["weights"][cfg["live_variant"]])
    df["fused"] = stream.sustained(df, cfg["alert_ticks"])
    alert = stream.first_alert(df, threshold(locked)).iloc[0]
    return df, None if np.isnan(alert) else float(alert)


# P(AI voice) from the voice score: logistic fit on In-the-Wild VAL clips, phone channel
AI_VOICE_COEF, AI_VOICE_INTERCEPT = -2.0545, -5.3281


def ai_voice(voice):
    return 1 / (1 + np.exp(-(AI_VOICE_COEF * voice + AI_VOICE_INTERCEPT)))


def scam_risk(fused, threshold):
    """The fused score rescaled so the alert threshold sits at 50%, for display."""
    odds = (fused / (1 - fused)) / (threshold / (1 - threshold))
    return odds / (1 + odds)


def plot_call(df, threshold, alert, words_from_s):
    """Scam risk over the call, and the two signals behind it, for a non-technical reader."""
    t = df["t"]
    risk = 100 * scam_risk(df["fused"], threshold)
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 5.5), gridspec_kw={"height_ratios": [3, 2]}
    )
    top.axhspan(50, 100, color="#fde2e1")
    top.axhspan(0, 50, color="#e3f4e6")
    for y, label, color in [(0.95, "Potential scam", "#b42318"), (0.05, "Looks safe", "#1a7f37")]:
        va = "top" if y > 0.5 else "bottom"
        top.text(0.99, y, label, transform=top.transAxes, ha="right", va=va, color=color)
    top.plot(t, risk, color="black", lw=2)
    if alert is not None:
        top.axvline(alert, color="#b42318", lw=1.5)
        top.annotate(
            f"Potential scam detected at {alert:.0f} s",
            (alert, 50),
            xytext=(6, 10),
            textcoords="offset points",
            color="#b42318",
            fontweight="bold",
        )
    top.set_ylim(0, 100)
    top.set_ylabel("Scam risk (%)")
    top.set_title("How risky does the call look, second by second?", loc="left")

    words = df["intent"].where(t >= words_from_s)  # before the first check nothing was heard
    bottom.plot(t, 100 * words, color="#e8710a", lw=2, label="Scam intent in the words")
    bottom.plot(t, 100 * ai_voice(df["voice"]), color="#7b3fe4", lw=2, label="AI-sounding voice")
    bottom.set_ylim(0, 105)
    bottom.set_ylabel("Score (%)")
    bottom.set_xlabel("Seconds into the call")
    bottom.set_title("What Earshot is listening to", loc="left")
    bottom.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
