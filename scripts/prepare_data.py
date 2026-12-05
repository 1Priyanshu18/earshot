"""Download datasets (if needed) and write their manifests.

uv run python scripts/prepare_data.py robocall bothbosu
python scripts/prepare_data.py in_the_wild --root /kaggle/working/data --out /kaggle/working
"""

import argparse
from pathlib import Path

import pandas as pd

from earshot import data
from earshot.utils import load_config

AUDIO = {"asvspoof2019_la", "in_the_wild", "robocall"}

ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="+")
ap.add_argument("--root", default="data", help="data folder (or an attached Kaggle dataset)")
ap.add_argument("--out", default="manifests")
ap.add_argument("--force", action="store_true", help="rebuild a manifest that already exists")
args = ap.parse_args()

cfg = load_config("configs/data.yaml")
seed = cfg["split_seed"]
root = Path(args.root)

for name in args.datasets:
    ds = cfg["datasets"][name]
    out = Path(args.out) / f"{name}.csv"
    if out.exists() and not args.force:
        print(f"{out} exists, skipping (splits are frozen; --force to rebuild)")
        continue

    if "url" in ds:
        data.fetch(ds["url"], root / name)
    for url in ds.get("urls", []):
        data.fetch(url, root / name / Path(url).stem)

    if name == "asvspoof2019_la":
        df = data.build_asvspoof(root)
    elif name == "callcenter_en":
        df = data.build_callcenter_en(root / name, ds["split"], seed, ds["n_calls"])
        df["path"] = name + "/" + df["path"]
    else:
        build = getattr(data, f"build_{name}")
        df = build(root / name, ds["split"], seed)
        df["path"] = name + "/" + df["path"]

    if name in AUDIO:
        df = data.add_durations(df, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.write_manifest(df, out)
    print(pd.crosstab(df["split"], df["label"]), "\n")
