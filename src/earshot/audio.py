import subprocess
from pathlib import Path

import soundfile as sf


def read_audio(path):
    """Mono float32 samples and the sample rate."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def to_16k_mono(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000"]
    subprocess.run([*cmd, str(dst)], check=True, stdin=subprocess.DEVNULL)
    return Path(dst)
