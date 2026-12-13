# Pretrains a time series encoder on data/pretrain.npz, run with python model_architecture/pretrain.py
# Progress is saved in runs/<run_name> so running it again after a stop picks up where it left off,
# and the finished encoder is saved in models/pretrained


from pathlib import Path

import torch

from hope_config import TimeSeriesConfig, PretrainConfig
from hope_models import build_encoder, save_encoder
from hope_data import load_pretraining_data
from hope_training import pretrain


# Settings
run_name = "baseline"
model_config = TimeSeriesConfig()   # TimeSeriesConfig(cms_intervals=(16, 8, 4, 2, 1)) for the inverted CMS
pretrain_config = PretrainConfig()


if __name__ == "__main__":
    # data, runs and models are one folder up from this file
    root = Path(__file__).resolve().parent.parent
    x, valid_length = load_pretraining_data(root / "data" / "pretrain.npz")

    # Seed before building so the model starts with the same weights every time
    torch.manual_seed(pretrain_config.seed)
    encoder = build_encoder(model_config)

    pretrain(encoder, x, valid_length, pretrain_config, run_folder=root / "runs" / run_name)

    save_encoder(encoder, root / "models" / "pretrained" / run_name)
    print(f"Saved models/pretrained/{run_name}.pt")
