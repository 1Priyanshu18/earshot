import hashlib
import json
import re
import time
import urllib.request
import zipfile
from itertools import accumulate
from pathlib import Path

import pandas as pd
import soundfile as sf

from earshot.audio import to_16k_mono

COLUMNS = ["utt_id", "dataset", "path", "label", "group", "split"]


# downloading


def download(url, dst):
    dst = Path(dst)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    print(f"downloading {url}")
    for attempt in range(3):  # Hugging Face's CDN sometimes drops the connection
        try:
            urllib.request.urlretrieve(url, tmp)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    tmp.rename(dst)
    return dst


def fetch(url, out_dir):
    """Download url into out_dir. A zip is extracted there and then deleted."""
    out_dir = Path(out_dir)
    if not url.endswith(".zip"):
        return download(url, out_dir / Path(url).name)
    if out_dir.exists():
        return out_dir
    zip_path = download(url, out_dir.with_name(out_dir.name + ".zip"))
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    zip_path.unlink()
    return out_dir


# splits


def assign_splits(groups, fractions, seed):
    """Hash each group to a split, so a group never crosses splits and the result
    does not depend on row order."""
    edges = list(zip(accumulate(fractions.values()), fractions, strict=True))
    assert abs(edges[-1][0] - 1) < 1e-9, f"fractions must sum to 1: {fractions}"

    def pick(group):
        h = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:15], 16) / 16**15
        return next(name for edge, name in edges if h < edge)

    return groups.map({g: pick(g) for g in groups.unique()})


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def script_families(ids, texts, k=5, min_overlap=0.5):
    """Group near-duplicate scripts. Two texts are linked when at least half of the
    shorter one's word 5-grams also appear in the other (catches cut and edited copies)."""
    ids = list(ids)
    grams = []
    for t in texts:
        w = normalize(t).split()
        n = max(1, len(w) - k + 1) if w else 0
        grams.append({" ".join(w[i : i + k]) for i in range(n)})

    parent = list(range(len(ids)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if grams[i] and grams[j]:
                shared = len(grams[i] & grams[j])
                if shared / min(len(grams[i]), len(grams[j])) >= min_overlap:
                    a, b = root(i), root(j)
                    parent[max(a, b)] = min(a, b)

    # name each family after its smallest id
    roots = [root(i) for i in range(len(ids))]
    name = {}
    for i, r in enumerate(roots):
        name[r] = min(name.get(r, ids[i]), ids[i])
    return [name[r] for r in roots]


# manifests


def check_manifest(df):
    assert not set(COLUMNS) - set(df.columns), f"missing columns: {set(COLUMNS) - set(df.columns)}"
    assert not df["utt_id"].duplicated().any(), "duplicate utt_id"
    assert set(df["split"]) <= {"TRAIN", "VAL", "TEST"}, set(df["split"])
    leaks = df.groupby("group")["split"].nunique().loc[lambda n: n > 1]
    assert leaks.empty, f"groups in more than one split: {list(leaks.index[:5])}"


def write_manifest(df, path):
    check_manifest(df)
    cols = COLUMNS + [c for c in df.columns if c not in COLUMNS]
    df[cols].sort_values("utt_id").to_csv(path, index=False, lineterminator="\n")


def read_manifest(path):
    df = pd.read_csv(path, dtype={c: str for c in COLUMNS}, keep_default_na=False)
    check_manifest(df)
    return df


# datasets (paths in a manifest are relative to the data root)


def _find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _rel(path, root):
    return Path(path).relative_to(root).as_posix()


ASV_PARTS = [
    ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train", "TRAIN"),
    ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev", "VAL"),
    ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval", "TEST"),
]


def build_asvspoof(root):
    # official partitions; root can be our data folder or the attached Kaggle copy
    protocols = _find(root, "ASVspoof2019_LA_cm_protocols")
    rows = []
    for proto, folder, split in ASV_PARTS:
        for line in (protocols / proto).read_text().split("\n"):
            if line.strip():
                speaker, utt, _, attack, key = line.split()
                path = protocols.parent / folder / "flac" / f"{utt}.flac"
                rows.append([utt, "asvspoof2019_la", _rel(path, root), key, speaker, split, attack])
    return pd.DataFrame(rows, columns=COLUMNS + ["attack"])


def build_in_the_wild(root, fractions, seed):
    meta_path = _find(root, "meta.csv")
    meta = pd.read_csv(meta_path)
    df = pd.DataFrame(
        {
            "utt_id": "itw_" + meta["file"].str.removesuffix(".wav"),
            "dataset": "in_the_wild",
            "path": [_rel(meta_path.parent / f, root) for f in meta["file"]],
            "label": meta["label"].map({"spoof": "spoof", "bona-fide": "bonafide"}),
            "group": "itw_" + meta["speaker"],
        }
    )
    df["split"] = assign_splits(df["group"], fractions, seed)
    return df


def build_robocall(root, fractions, seed):
    meta_path = _find(root, "metadata.csv")
    meta = pd.read_csv(meta_path)
    # some recordings are listed under two FTC letters: keep one row per file
    meta = meta[meta["language"] == "en"].drop_duplicates("file_name")
    ids = "robo_" + meta["file_name"].map(lambda f: Path(f).stem)
    df = pd.DataFrame(
        {
            "utt_id": ids,
            "dataset": "robocall",
            "path": [_rel(meta_path.parent / f, root) for f in meta["file_name"]],
            "label": "scam",
            # one scam script was sent through many carriers, so group by script family
            "group": ["fam_" + g for g in script_families(ids, meta["transcript"])],
        }
    )
    df["split"] = assign_splits(df["group"], fractions, seed)
    return df


def build_bothbosu(root, fractions, seed):
    csv_path = _find(root, "*.csv")
    src = pd.read_csv(csv_path)
    ids = pd.Series([f"bothbosu_{i:04d}" for i in range(len(src))])
    df = pd.DataFrame(
        {
            "utt_id": ids,
            "dataset": "bothbosu",
            "path": _rel(csv_path, root),
            "label": src["label"].map({1: "scam", 0: "normal"}),
            # identical conversations share a group
            "group": ids.groupby(src["conversation"].map(normalize)).transform("first"),
            "row": range(len(src)),
        }
    )
    df["split"] = assign_splits(df["group"], fractions, seed)
    return df


def build_bothbosu_agents(root, fractions, seed):
    # legitimate business calls (appointment, delivery, insurance, wrong number) vs scams
    csv_path = _find(root, "agent_conversation_all.csv")
    src = pd.read_csv(csv_path)
    ids = pd.Series([f"agents_{i:04d}" for i in range(len(src))])
    df = pd.DataFrame(
        {
            "utt_id": ids,
            "dataset": "bothbosu_agents",
            "path": _rel(csv_path, root),
            "label": src["labels"].map({1: "scam", 0: "normal"}),
            "group": ids.groupby(src["dialogue"].map(normalize)).transform("first"),
            "type": src["type"],
            "row": range(len(src)),
        }
    )
    df["split"] = assign_splits(df["group"], fractions, seed)
    return df


def build_callcenter_en(root, fractions, seed, n_calls):
    # real normal calls, text only (word timestamps in ms). Each call is its own group.
    files = sorted(f for f in Path(root).rglob("*.json") if "__MACOSX" not in f.parts)
    picked = pd.Series(files).sample(n=min(n_calls, len(files)), random_state=seed)
    rows = []
    for f in sorted(picked):
        call = json.loads(f.read_text(encoding="utf-8"))
        if call["words"]:
            rows.append(
                [
                    f"cc_{f.stem.removesuffix('_transcript')}",
                    f.parent.name,
                    _rel(f, root),
                    call["audio_duration"],
                ]
            )
    df = pd.DataFrame(rows, columns=["utt_id", "domain", "path", "duration_s"])
    df = df.assign(dataset="callcenter_en", label="normal", group=df["utt_id"])
    df["split"] = assign_splits(df["group"], fractions, seed)
    return df


def add_durations(df, root):
    """Add duration_s. Files that are not 16 kHz mono get a converted copy in root/16k."""
    paths, durations = [], []
    for rel in df["path"]:
        info = sf.info(Path(root) / rel)
        if info.samplerate != 16000 or info.channels != 1:
            dst = Path(root) / "16k" / Path(rel).with_suffix(".wav")
            to_16k_mono(Path(root) / rel, dst)
            rel = _rel(dst, root)
        paths.append(rel)
        durations.append(round(info.duration, 3))
    return df.assign(path=paths, duration_s=durations)
