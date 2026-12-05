import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2Config

from earshot import voice
from earshot.nes2net import XLSRNes2NetX
from earshot.utils import load_config


def test_eer_known_values():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    assert voice.eer(np.array([8, 7, 6, 5, 4, 3, 2, 1.0]), labels) == 0
    assert voice.eer(np.array([8, 7, 6, 1, 5, 4, 3, 2.0]), labels) == 0.25


def test_fit_window_tiles_short_and_crops_long():
    short = np.arange(10.0)
    assert np.array_equal(voice.fit_window(short, n=25)[:20], np.tile(short, 2))
    long = np.arange(100.0)
    assert np.array_equal(voice.fit_window(long, start=30, n=25), long[30:55])


def test_voice_clips_window_and_label(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(8000, np.float32), 16000)
    df = pd.DataFrame({"path": ["a.wav"], "label": ["bonafide"]})
    x, y = voice.VoiceClips(df, tmp_path)[0]
    assert x.shape == (voice.WINDOW,) and y == 1


def test_phone_collate_codes_all_or_none():
    batch = [(torch.randn(voice.WINDOW) * 0.1, i % 2) for i in range(3)]
    x0, y = voice.PhoneCollate(0.0)(batch)
    x1, _ = voice.PhoneCollate(1.0)(batch)
    assert torch.equal(x0, torch.stack([b[0] for b in batch])) and y.tolist() == [0, 1, 0]
    assert x1.shape == x0.shape and not torch.isclose(x1, x0, atol=1e-3).all(dim=1).any()


def test_models_give_two_logits():
    x = torch.randn(2, voice.WINDOW)
    arch = load_config("configs/voice.yaml")["models"]["aasist_l"]["arch"]
    assert voice.logits(voice.build_model("aasist_l", arch).eval(), x).shape == (2, 2)
    tiny = Wav2Vec2Config(
        hidden_size=64, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64
    )
    assert XLSRNes2NetX(tiny).eval()(x).shape == (2, 2)
