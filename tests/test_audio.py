import shutil
import subprocess

import numpy as np
import soundfile as sf

from earshot.audio import phone_channel, read_audio, to_16k_mono


def test_convert_stereo_44k_to_16k_mono(tmp_path):
    t = np.arange(44100) / 44100
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "in.wav", np.stack([tone, tone], axis=1), 44100)
    out = to_16k_mono(tmp_path / "in.wav", tmp_path / "out.wav")
    x, sr = read_audio(out)
    assert sr == 16000 and x.ndim == 1 and abs(len(x) - 16000) < 100


def test_ffmpeg_has_g711():
    assert shutil.which("ffmpeg")
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    assert "pcm_mulaw" in out.stdout


def test_phone_channel_keeps_speech_band_and_cuts_above_4k():
    t = np.arange(16000) / 16000
    x = 0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)
    y = phone_channel(x)
    assert len(y) == len(x)
    # 1 s of audio, so FFT bin i is i Hz
    X, Y = abs(np.fft.rfft(x)), abs(np.fft.rfft(y))
    assert Y[1000] > 0.8 * X[1000]
    assert Y[6000] < 0.01 * X[6000]
