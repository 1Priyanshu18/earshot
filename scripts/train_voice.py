import argparse
import subprocess
from pathlib import Path

import pandas as pd
import torch
import yaml

from earshot import voice
from earshot.data import download, read_manifest
from earshot.nes2net import from_fairseq
from earshot.utils import load_config, set_seed


def main():
    p = argparse.ArgumentParser(
        description="Train or load a voice model, then score the VAL (or TEST) sets."
    )
    p.add_argument("model", help="aasist | aasist_l | xlsr_nes2net")
    p.add_argument(
        "--pretrained", action="store_true", help="score the official weights, no training"
    )
    p.add_argument("--finetune", action="store_true", help="train from the official weights")
    p.add_argument("--checkpoint", help="score our own trained weights (best.pt), no training")
    p.add_argument("--split", default="VAL", choices=["VAL", "TEST"])
    p.add_argument("--asv-root", required=True)
    p.add_argument("--itw-root", required=True)
    p.add_argument("--config", default="configs/voice.yaml")
    p.add_argument("--out", default="runs")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["models"][args.model]
    run = args.model + ("_pretrained" if args.pretrained else "_finetune" if args.finetune else "")
    out = Path(args.out) / run
    out.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    info = {"run": run, "seed": cfg["seed"], "git_sha": sha, "config": mcfg}
    (out / "run.yaml").write_text(yaml.safe_dump(info, sort_keys=False))

    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = voice.build_model(args.model, mcfg.get("arch")).to(device)
    asv = read_manifest("manifests/asvspoof2019_la.csv")
    itw = read_manifest("manifests/in_the_wild.csv")
    train_cfg = mcfg.get("train", {})

    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    elif args.pretrained or args.finetune:
        weights = download(mcfg["weights"], out / "weights.pth")
        state = torch.load(weights, map_location=device)
        if args.model.startswith("xlsr"):
            state = from_fairseq(state)
        model.load_state_dict(state)
    if not args.pretrained and not args.checkpoint:
        train_set = voice.VoiceClips(asv[asv["split"] == "TRAIN"], args.asv_root, train=True)
        val_set = voice.VoiceClips(asv[asv["split"] == "VAL"], args.asv_root)
        voice.train(model, train_set, val_set, train_cfg, out, device)

    # TEST is read once, in the Phase 4 evaluation
    rows = []
    sets = [("asvspoof2019_la", asv, args.asv_root), ("in_the_wild", itw, args.itw_root)]
    for name, df, root in sets:
        part = df[df["split"] == args.split]
        for channel, phone_p in [("clean", 0.0), ("phone", 1.0)]:
            clips = voice.VoiceClips(part, root)
            loader = voice.loader(clips, 64, phone_p)
            scores = voice.score(model, loader, device, train_cfg.get("amp", False))
            rows.append(
                pd.DataFrame({"utt_id": part["utt_id"], "channel": channel, "score": scores})
            )
            print(f"{run} {name} {args.split} {channel}: EER {voice.eer(scores, clips.labels):.2%}")

    Path(args.results).mkdir(parents=True, exist_ok=True)
    pd.concat(rows).round(4).to_csv(
        Path(args.results) / f"voice_{run}_{args.split.lower()}.csv", index=False
    )


if __name__ == "__main__":
    main()
