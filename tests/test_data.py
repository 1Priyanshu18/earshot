import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from earshot import data

FRAC = {"VAL": 0.2, "TEST": 0.8}


def wav(path, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(sr // 2, dtype="float32"), sr)


def test_splits_ignore_row_order_and_keep_groups_together():
    g = pd.Series([f"spk{i % 300}" for i in range(900)])
    a = data.assign_splits(g, FRAC, seed=1)
    b = data.assign_splits(g.sample(frac=1, random_state=0), FRAC, seed=1).sort_index()
    assert (a == b).all()
    assert pd.DataFrame({"g": g, "s": a}).groupby("g")["s"].nunique().max() == 1
    assert abs((a == "VAL").mean() - 0.2) < 0.06


def test_leak_is_caught():
    df = pd.DataFrame({c: ["x", "y"] for c in data.COLUMNS} | {"group": ["a", "a"]})
    df["split"] = ["VAL", "TEST"]
    with pytest.raises(AssertionError, match="more than one split"):
        data.check_manifest(df)


def test_script_families_link_cut_copies_only():
    texts = [
        "this is amazon we noticed an order for an iphone on your account press one to cancel",
        "We noticed an order for an iPhone on your account, press one to cancel.",
        "your car warranty is about to expire press nine to speak to an agent today",
        "",
    ]
    assert data.script_families(["c", "a", "b", "d"], texts) == ["a", "a", "b", "d"]


def test_asvspoof(tmp_path):
    proto = tmp_path / "LA" / "LA" / "ASVspoof2019_LA_cm_protocols"
    proto.mkdir(parents=True)
    (proto / "ASVspoof2019.LA.cm.train.trn.txt").write_text("LA_0079 LA_T_1 - A01 spoof\n")
    (proto / "ASVspoof2019.LA.cm.dev.trl.txt").write_text("LA_0069 LA_D_1 - - bonafide\n")
    (proto / "ASVspoof2019.LA.cm.eval.trl.txt").write_text("LA_0039 LA_E_1 - A17 spoof\n")
    df = data.build_asvspoof(tmp_path)
    data.check_manifest(df)
    assert df["split"].tolist() == ["TRAIN", "VAL", "TEST"]
    assert df["path"][0] == "LA/LA/ASVspoof2019_LA_train/flac/LA_T_1.flac"


def test_in_the_wild(tmp_path):
    pd.DataFrame(
        {
            "file": [f"{i}.wav" for i in range(40)],
            "speaker": [f"Person {i % 8}" for i in range(40)],
            "label": ["spoof", "bona-fide"] * 20,
        }
    ).to_csv(tmp_path / "meta.csv", index=False)
    df = data.build_in_the_wild(tmp_path, FRAC, seed=1)
    data.check_manifest(df)
    assert set(df["label"]) == {"spoof", "bonafide"}


def test_robocall(tmp_path):
    files = [f"audio/{i}.wav" for i in range(4)]
    for f in files[:3]:
        wav(tmp_path / f)
    wav(tmp_path / files[2], sr=8000)  # one file needs conversion
    pd.DataFrame(
        {
            "file_name": files[:3] + [files[0]],  # file 0 is listed under two letters
            "language": ["en", "en", "en", "en"],
            "transcript": ["your car warranty expires", "other", "Your CAR warranty expires!", "x"],
        }
    ).to_csv(tmp_path / "metadata.csv", index=False)
    df = data.add_durations(data.build_robocall(tmp_path, FRAC, seed=1), tmp_path)
    data.check_manifest(df)
    assert len(df) == 3
    assert df["group"][0] == df["group"][2]
    assert df["path"][2] == "16k/audio/2.wav" and Path(tmp_path / "16k/audio/2.wav").exists()
    assert (df["duration_s"] == 0.5).all()


def test_bothbosu(tmp_path):
    pd.DataFrame(
        {"conversation": ["A: hi", "A: verify your account", "A: Hi!"], "label": [0, 1, 0]}
    ).to_csv(tmp_path / "gen.csv", index=False)
    df = data.build_bothbosu(tmp_path, {"TRAIN": 0.8, "VAL": 0.2}, seed=1)
    data.check_manifest(df)
    assert df["label"].tolist() == ["normal", "scam", "normal"]
    assert df["group"][0] == df["group"][2] == "bothbosu_0000"


def test_callcenter_en(tmp_path):
    for i in range(6):
        words = [{"text": "hello", "start": 0, "end": 400}] if i else []  # call 0 is empty
        f = tmp_path / "insurance" / f"call{i}_transcript.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"audio_duration": 300, "words": words}))
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "._call1_transcript.json").write_text("junk")
    df = data.build_callcenter_en(tmp_path, FRAC, seed=1, n_calls=10)
    data.check_manifest(df)
    assert sorted(df["utt_id"]) == [f"cc_call{i}" for i in range(1, 6)]
    assert (df["domain"] == "insurance").all()


MANIFESTS = sorted((Path(__file__).parents[1] / "manifests").glob("*.csv"))


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_committed_manifest(path):
    df = data.read_manifest(path)
    if path.stem in {"in_the_wild", "robocall", "callcenter_en"}:
        assert set(df["split"]) <= {"VAL", "TEST"}, "test-only data must never be trained on"
