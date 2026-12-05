import subprocess
from pathlib import Path

import numpy as np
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


def _ffmpeg_pipe(data, in_args, out_args):
    cmd = ["ffmpeg", "-loglevel", "error", *in_args, "-i", "pipe:", *out_args, "pipe:"]
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout


def phone_channel(x):
    """16 kHz float audio through an 8 kHz G.711 u-law phone line and back to 16 kHz."""
    mono16k = ["-f", "f32le", "-ar", "16000", "-ac", "1"]
    mulaw8k = ["-f", "mulaw", "-ar", "8000", "-ac", "1"]
    coded = _ffmpeg_pipe(np.asarray(x, np.float32).tobytes(), mono16k, mulaw8k)
    y = np.frombuffer(_ffmpeg_pipe(coded, mulaw8k, mono16k), np.float32)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
