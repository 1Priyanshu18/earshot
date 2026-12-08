import numpy as np
import pandas as pd

from earshot import stream


def test_voice_windows_end_every_hop():
    x = np.arange(6 * stream.SR + 100, dtype=np.float32)
    times, windows = stream.voice_windows(x, hop_s=1)
    assert times == [1, 2, 3, 4, 5, 6]
    assert windows.shape == (6, 64000)
    assert windows[4][0] == 1 * stream.SR and windows[4][-1] == 5 * stream.SR - 1


def test_human_voice_trace_uses_one_speaker_and_covers_the_call():
    clips = pd.DataFrame(
        {"group": ["a", "a", "b"], "duration_s": [2.0, 3.0, 4.0], "score": [1.0, 2.0, 9.0]}
    )
    times, scores = stream.human_voice_trace(clips, 12, 1, np.random.default_rng(0))
    assert len(times) == 12
    assert set(scores) <= {1.0, 2.0} or set(scores) == {9.0}


def test_ticks_take_latest_intent():
    voice = pd.DataFrame({"utt_id": "c", "t": [1, 2, 5, 6], "voice": 0.0})
    intent = pd.DataFrame({"utt_id": "c", "t": [0, 5], "intent": [0.1, 0.9]})
    assert stream.ticks(voice, intent)["intent"].tolist() == [0.1, 0.1, 0.9, 0.9]


def test_threshold_and_first_alert():
    normal = pd.DataFrame(
        {"utt_id": list("aabb"), "t": [1, 2, 1, 2], "fused": [0.1, 0.3, 0.2, 0.6]}
    )
    thr = stream.pick_threshold(normal, 0.5)
    robo = pd.DataFrame({"utt_id": list("xxyy"), "t": [1, 2, 1, 2], "fused": [0.2, 0.9, 0.1, 0.2]})
    alert = stream.first_alert(robo, thr)
    assert alert["x"] == 2 and np.isnan(alert["y"])


def test_sustained_needs_k_ticks_in_a_row():
    df = pd.DataFrame({"utt_id": list("aaab"), "t": [1, 2, 3, 1], "fused": [0.9, 0.2, 0.8, 0.9]})
    out = stream.sustained(df, 2)
    assert np.isnan(out[0]) and out[1] == 0.2 and out[2] == 0.2 and np.isnan(out[3])


def test_ticks_average_voice_over_the_call_so_far():
    voice = pd.DataFrame(
        {"utt_id": ["a", "a", "a", "b"], "t": [1, 2, 3, 1], "voice": [1.0, 3.0, 5.0, 7.0]}
    )
    intent = pd.DataFrame({"utt_id": ["a", "b"], "t": [0, 0], "intent": [0.5, 0.5]})
    assert stream.ticks(voice, intent)["voice"].tolist() == [1.0, 2.0, 3.0, 7.0]
