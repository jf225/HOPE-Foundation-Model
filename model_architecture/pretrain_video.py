# Pretrains the HOPE block on eMotions features, run with
#   python model_architecture/pretrain_video.py --run_name video_baseline
# after build_video_dataset.py. Uses only the TRAIN videos for training and the DEV videos for held-out losses.
#
# It follows hope_training.pretrain (same optimizers, one backward per loss, a checkpoint every epoch, seeding each
# epoch so a stopped run resumes where it left off) but reads batches from the .npz files with a DataLoader, so the
# dataset does not have to fit in one tensor, every batch is padded only to its own longest video, and videos over
# max_tokens get a fresh random window each epoch.
#
# Results go in runs/<run_name>/ (losses.csv, checkpoint.pt, run.json) and the encoders in
#   models/pretrained/<run_name>.pt/.json         after the last epoch
#   models/pretrained/<run_name>_best.pt/.json    the epoch with the lowest weighted DEV loss
# Memory: it grows linearly with --batch_size and --max_tokens. Measured on CPU with dim 128, max_tokens 128: about
# 0.13 GB per video for the masked loss and 0.27 GB per video for the contrastive loss (two views), on top of
# ~0.7 GB. Lower --batch_size or --max_tokens if the device runs out. There is no gradient accumulation, because the
# CMS update intervals count optimizer steps and accumulating would change when each level fires.
# Settings that matter for the comparisons:  --cms_intervals 16,8,4,2,1 (inverted CMS),  --losses masked  or
# contrastive,  --visual_only,  --seed.

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
import sys

import torch
import torch.nn as nn

from hope_config import PretrainConfig, pick_device, save_config
from hope_training import load_checkpoint, make_pretraining_optimizers, pretrain_step, save_checkpoint
from video_models import VideoConfig, build_video_encoder, save_video_encoder

new_path = str(Path(__file__).resolve().parent.parent)
sys.path.append(new_path)
from data.eMotions.video_data import load_splits, load_standardizers, make_loader
sys.path.remove(new_path)

from masked_video_loss import MaskedFeatureLoss
from video_contrastive_loss import FeatureContrastiveLoss


class WeightedLoss(nn.Module):
    # hope_training.pretrain_step adds up the losses as they are, so a weight lives inside the loss
    def __init__(self, loss, weight=1.0):
        super().__init__()
        if weight <= 0:
            raise ValueError("loss weights must be positive, leave a loss out with --losses instead")
        self.loss, self.weight = loss, float(weight)

    def forward(self, encoder, x, valid_length):
        return self.weight * self.loss(encoder, x, valid_length)


def parse_args(argv=None):
    root = Path(__file__).resolve().parent.parent
    defaults = PretrainConfig()
    model = VideoConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", required=True, help="letters, digits, _ and - only")
    p.add_argument("--data_dir", default=str(root / "data" / "eMotions"), help="folder build_video_dataset.py wrote")
    p.add_argument("--root", default=str(root), help="runs and models folders go here")
    p.add_argument("--feature_dir", default=None, help="overrides the folder recorded in splits.json")
    # model
    p.add_argument("--dim", type=int, default=model.dim)
    p.add_argument("--cms_intervals", default=",".join(map(str, model.cms_intervals)),
                   help="smallest first = normal CMS, largest first = inverted")
    p.add_argument("--hidden_dims", default=",".join(map(str, model.cms_hidden_dims)))
    p.add_argument("--memory_chunk_size", type=int, default=model.memory_chunk_size)
    p.add_argument("--max_tokens", type=int, default=model.max_tokens)
    p.add_argument("--visual_only", action="store_true", help="ignore the audio features")
    # training
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--batch_size", type=int, default=defaults.batch_size)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    p.add_argument("--mask_ratio", type=float, default=defaults.mask_ratio)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--print_every", type=int, default=defaults.print_every)
    p.add_argument("--device", default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--losses", default="masked,contrastive", help="masked, contrastive or both")
    p.add_argument("--loss_weights", default="", help="like masked=1,contrastive=0.5")
    return p.parse_args(argv)


def parse_weights(text, names):
    weights = {name: 1.0 for name in names}
    for part in filter(None, text.split(",")):
        name, value = part.split("=")
        if name not in weights:
            raise ValueError(f"--loss_weights names {name!r}, which is not in --losses {sorted(weights)}")
        weights[name] = float(value)
    return weights


def build_losses(names, weights, config, mask_ratio):
    makers = {
        "masked": lambda: MaskedFeatureLoss(config.visual_dim, config.audio_dim, config.dim, ratio=mask_ratio),
        "contrastive": lambda: FeatureContrastiveLoss(config.visual_dim, config.audio_dim, config.dim),
    }
    unknown = [n for n in names if n not in makers]
    if unknown:
        raise ValueError(f"unknown losses {unknown}, choose from {sorted(makers)}")
    return {name: WeightedLoss(makers[name](), weights[name]) for name in names}


def dev_losses(encoder, losses, loader, device):
    # Unweighted losses on the dev videos. The masks and augmentations are drawn from a fixed seed, so the number
    # changes between epochs only because the model changed.
    encoder.eval()
    totals = {name: 0.0 for name in losses}
    count = 0
    devices = [device] if device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(12345)
        for batch in loader:
            x, valid_length = batch["x"].to(device), batch["valid_length"].to(device)
            if len(x) < 2:                  # the contrastive loss needs a second video as a negative
                continue
            for name, loss in losses.items():
                totals[name] += loss(encoder, x, valid_length).item() / loss.weight * len(x)
            count += len(x)
    encoder.train()
    return {name: total / max(count, 1) for name, total in totals.items()} if count else None


def run(args):
    if not args.run_name.replace("_", "").replace("-", "").isalnum():
        raise SystemExit("--run_name may only have letters, digits, _ and - (a dot would break the .pt/.json names)")
    root = Path(args.root)
    run_folder = root / "runs" / args.run_name
    run_folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(pick_device(args.device))

    splits = load_splits(args.data_dir)
    feature_standardizer, _ = load_standardizers(Path(args.data_dir) / "stats.npz")
    dims = splits["feature_dims"]
    config = VideoConfig(dim=args.dim, memory_chunk_size=args.memory_chunk_size,
                         cms_intervals=tuple(int(v) for v in args.cms_intervals.split(",")),
                         cms_hidden_dims=tuple(int(v) for v in args.hidden_dims.split(",")),
                         visual_dim=dims["visual"], audio_dim=0 if args.visual_only else dims["audio"],
                         max_tokens=args.max_tokens)
    pretrain_config = PretrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                                     weight_decay=args.weight_decay, mask_ratio=args.mask_ratio, seed=args.seed,
                                     print_every=args.print_every, device=str(device))

    n_train, n_dev = len(splits["ids"]["train"]), len(splits["ids"]["dev"])
    if n_train < args.batch_size:
        # hope_training.pretrain would silently run 0 steps and log nan here
        raise SystemExit(f"batch_size {args.batch_size} is larger than the {n_train} training videos, use --batch_size")
    steps_per_epoch = n_train // args.batch_size           # the last partial batch is dropped, like pretrain()
    total_steps = steps_per_epoch * args.epochs
    updates = ", ".join(f"interval {c}: {total_steps // c}" for c in config.cms_intervals)
    print(f"Running on {device}: {n_train:,} train / {n_dev:,} dev videos, {steps_per_epoch:,} steps per epoch, "
          f"{total_steps:,} steps in all. CMS updates over the run: {updates}", flush=True)

    # Same seeding as pretrain.py so a seed gives the same starting weights every time
    torch.manual_seed(args.seed)
    encoder = build_video_encoder(config).to(device)
    loss_names = [n for n in args.losses.split(",") if n]
    weights = parse_weights(args.loss_weights, loss_names)
    losses = {name: loss.to(device) for name, loss in build_losses(loss_names, weights, config, args.mask_ratio).items()}
    main_opt, cms_opt = make_pretraining_optimizers(encoder, losses, args.lr, args.weight_decay)

    train_loader = make_loader(splits, "train", feature_standardizer, config.audio_dim > 0, args.batch_size,
                               args.max_tokens, train=True, num_workers=args.num_workers,
                               feature_dir=args.feature_dir, drop_last=True)
    dev_loader = None
    if n_dev:
        dev_loader = make_loader(splits, "dev", feature_standardizer, config.audio_dim > 0,
                                 min(args.batch_size, n_dev), args.max_tokens, train=False,
                                 num_workers=args.num_workers, feature_dir=args.feature_dir)

    # Resume after the last finished epoch, otherwise start a new loss log
    start_epoch, best = 1, {"epoch": None, "dev_total": float("inf")}
    checkpoint_path, progress_path, log_path = run_folder / "checkpoint.pt", run_folder / "progress.json", run_folder / "losses.csv"
    columns = ["epoch", *losses, *[f"dev_{n}" for n in losses], "dev_total", "minutes"]
    if checkpoint_path.exists():
        start_epoch = load_checkpoint(checkpoint_path, encoder, losses, main_opt, cms_opt, device) + 1
        if progress_path.exists():
            best = json.loads(progress_path.read_text())
        print(f"Resuming from epoch {start_epoch}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(columns)
        save_config(config, run_folder / "model_config.json")
        (run_folder / "run.json").write_text(json.dumps(
            {"args": vars(args), "pretrain_config": asdict(pretrain_config), "loss_weights": weights}, indent=1))

    encoder.train()
    models = root / "models" / "pretrained"
    for epoch in range(start_epoch, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        totals = {name: torch.zeros((), device=device) for name in losses}
        started = time.time()

        for step, batch in enumerate(train_loader):
            x, valid_length = batch["x"].to(device), batch["valid_length"].to(device)
            values = pretrain_step(encoder, losses, x, valid_length, main_opt, cms_opt)
            for name in losses:
                totals[name] += values[name] / losses[name].weight
            if args.print_every and (step + 1) % args.print_every == 0:
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch}", flush=True)

        train_avg = {name: (totals[name] / steps_per_epoch).item() for name in losses}
        dev_avg = dev_losses(encoder, losses, dev_loader, device) if dev_loader else None
        dev_total = None if dev_avg is None else sum(losses[n].weight * v for n, v in dev_avg.items())
        minutes = (time.time() - started) / 60

        text = ", ".join(f"{n} {v:.4f}" for n, v in train_avg.items())
        if dev_avg:
            text += " | dev " + ", ".join(f"{n} {v:.4f}" for n, v in dev_avg.items())
        print(f"Epoch {epoch}/{args.epochs}: {text} ({minutes:.1f} min)", flush=True)

        with open(log_path, "a", newline="") as f:
            row = [epoch] + [f"{v:.6f}" for v in train_avg.values()]
            row += [f"{dev_avg[n]:.6f}" for n in losses] if dev_avg else [""] * len(losses)
            row += [f"{dev_total:.6f}" if dev_total is not None else "", f"{minutes:.2f}"]
            csv.writer(f).writerow(row)

        if dev_total is not None and dev_total < best["dev_total"]:
            best = {"epoch": epoch, "dev_total": dev_total}
            save_video_encoder(encoder, models / f"{args.run_name}_best")
        save_checkpoint(checkpoint_path, epoch, encoder, losses, main_opt, cms_opt)
        progress_path.write_text(json.dumps(best))

    save_video_encoder(encoder, models / args.run_name)
    msg = f"Saved models/pretrained/{args.run_name}.pt"
    if best["epoch"] is not None:
        msg += f" and {args.run_name}_best.pt (epoch {best['epoch']}, dev loss {best['dev_total']:.4f})"
    print(msg, flush=True)


if __name__ == "__main__":
    run(parse_args())
