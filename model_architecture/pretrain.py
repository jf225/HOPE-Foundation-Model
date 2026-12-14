# Pretrains a time series encoder on data/pretrain.npz
# Run with python model_architecture/pretrain.py <run name>, for example python model_architecture/pretrain.py adaptive
# Progress is saved in runs/ so running it again after a stop picks up where it left off,
# and the finished encoder is saved in models/pretrained/
# The adaptive gating runs and their controls go in their own adaptive_gating folder in both,
# so they never touch the baseline and inverted results


import sys
from pathlib import Path

import torch

from hope_config import TimeSeriesConfig, PretrainConfig
from hope_models import build_encoder, save_encoder
from hope_data import load_pretraining_data
from hope_training import pretrain


inverted = (16, 8, 4, 2, 1)

# Each run is its model settings, its training settings, a saved model to start from (None starts from scratch)
# and the folder it goes in under runs/ and models/pretrained/ ("" for neither)
runs = {
    "my_run": (TimeSeriesConfig(), PretrainConfig(), None, ""),

    # Adaptive gating, 10 more epochs on top of the finished baseline and inverted models
    "adaptive": (TimeSeriesConfig(adaptive_gating=True), PretrainConfig(epochs=10), "baseline", "adaptive_gating"),
    "adaptive_inverted": (TimeSeriesConfig(adaptive_gating=True, cms_intervals=inverted), PretrainConfig(epochs=10),
                          "inverted", "adaptive_gating"),

    # The same 10 more epochs with the intervals fixed, so any gain from the extra training alone shows up here too
    "baseline_more": (TimeSeriesConfig(), PretrainConfig(epochs=10), "baseline", "adaptive_gating"),
    "inverted_more": (TimeSeriesConfig(cms_intervals=inverted), PretrainConfig(epochs=10), "inverted", "adaptive_gating"),
}


if __name__ == "__main__":
    run_name = sys.argv[1] if len(sys.argv) > 1 else "my_run"
    if run_name not in runs:
        raise SystemExit(f"No run called {run_name}, the runs are {', '.join(runs)}")
    model_config, pretrain_config, start_from, folder = runs[run_name]

    # data, runs and models are one folder up from this file
    root = Path(__file__).resolve().parent.parent
    run_folder = root / "runs" / folder / run_name
    model_path = root / "models" / "pretrained" / folder / run_name

    # Never replace a saved model unless this is the same run picking up where it stopped
    if model_path.with_suffix(".pt").exists() and not (run_folder / "checkpoint.pt").exists():
        raise SystemExit(f"{model_path.with_suffix('.pt')} already exists, pick a new run name")

    x, valid_length = load_pretraining_data(root / "data" / "pretrain.npz")

    # Seed before building so the model starts with the same weights every time
    torch.manual_seed(pretrain_config.seed)
    encoder = build_encoder(model_config)

    # Start from a saved model. The adaptive CMS also stores its intervals, which saved models don't have,
    # so those start at the values in model_config instead. Anything else missing means the models don't match.
    if start_from is not None:
        weights = torch.load(root / "models" / "pretrained" / f"{start_from}.pt", map_location="cpu")
        missing, unexpected = encoder.load_state_dict(weights, strict=False)
        if unexpected or [key for key in missing if key != "hope.cms.update_rates"]:
            raise ValueError(f"{start_from}.pt doesn't match this model, missing {missing}, unexpected {unexpected}")
        print(f"Starting from models/pretrained/{start_from}.pt")

    pretrain(encoder, x, valid_length, pretrain_config, run_folder=run_folder)

    save_encoder(encoder, model_path)
    print(f"Saved {model_path.with_suffix('.pt')}")
