from faster_whisper import WhisperModel

from earshot.audio import phone_channel, read_audio


def load_whisper(size):
    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(model, path):
    """Words heard over the phone line, as [start_s, text] pairs."""
    x, sr = read_audio(path)
    assert sr == 16000, f"{path}: expected 16 kHz audio"
    segments, _ = model.transcribe(phone_channel(x), language="en", word_timestamps=True)
    return [[round(w.start, 2), w.word.strip()] for s in segments for w in s.words]
