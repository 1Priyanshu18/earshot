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


def plot_call(df, threshold, alert, title):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.5))
    top.plot(df["t"], df["voice"], color="tab:purple")
    top.axhline(0, color="grey", lw=0.8, ls=":")
    top.set_ylabel("voice score\n(mean so far)")
    top.set_title(title)
    bottom.plot(df["t"], df["intent"], color="tab:orange", label="intent (latest transcript)")
    bottom.plot(df["t"], df["fused"], color="tab:blue", label="fused")
    bottom.axhline(threshold, color="tab:red", lw=0.8, ls="--", label="alert threshold (VAL)")
    if alert is not None:
        bottom.axvline(alert, color="tab:red", lw=1.5, label=f"alert at {alert:.0f} s")
    bottom.set_ylim(0, 1.05)
    bottom.set_xlabel("seconds into the call")
    bottom.set_ylabel("score")
    bottom.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
