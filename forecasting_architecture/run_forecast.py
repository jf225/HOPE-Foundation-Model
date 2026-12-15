# Trains the KairosHOPE forecasting model with the existing pretrain_step and evaluates against naive baselines
#
#   python forecast_data.py --window 256                       # step 1 data
#   python run_forecast.py --preset base --steps 5000
#
#   python forecast_data.py --window 512                       # step 2 data
#   python run_forecast.py --preset long --head cross --steps 5000
#
# base: 256 reading window, 24 context patches + 8 query patches, short horizons
# long: 512 reading window, up to 64 context patches and horizons up to 24 patches (192 readings)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model_architecture"))

import argparse

import numpy as np
import torch

from forecast_embed import ForecastEmbedding
from forecast_eval import evaluate
from forecast_heads import CrossAttentionHead, FlattenHead, QueryPatchHead
from forecast_hope_block import ForecastHopeBlock
from forecast_loss import ForecastLoss
from forecast_model import ForecastEncoder, Forecaster
from timeseries_pretraining import make_pretraining_optimizers, pretrain_step   # reused unchanged


presets = {
    "base": dict(window=256, max_context=32, max_horizon=8, horizons=(8,), eval_context=192),
    "long": dict(window=512, max_context=64, max_horizon=24, horizons=(8, 16, 24), eval_context=448),
}


def build_head(name, preset):
    if name == "query":
        return QueryPatchHead()
    if name == "cross":
        return CrossAttentionHead()
    if name == "flatten":
        # Fixed shapes: one horizon, and a context of window - horizon readings
        horizon = preset["horizons"][0]
        return FlattenHead(preset["window"] // 8 - horizon, horizon)
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=presets, default="base")
    parser.add_argument("--head", choices=["query", "cross", "flatten"], default="query")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--use-stats", action="store_true", help="feed mean/std/last value to the query tokens")
    args = parser.parse_args()

    preset = presets[args.preset]
    if torch.cuda.is_available():
    	device = "cuda"
    elif torch.backends.mps.is_available():
    	device = "mps"
    else:
    	device = "cpu"

    embed = ForecastEmbedding(preset["max_context"], preset["max_horizon"], use_stats=args.use_stats)
    encoder = ForecastEncoder(ForecastHopeBlock(), embed).to(device)
    loss = ForecastLoss(build_head(args.head, preset), horizon_patches=preset["horizons"]).to(device)
    forecaster = Forecaster(encoder, loss.head)

    main_opt, cms_opt = make_pretraining_optimizers(encoder, {"forecast": loss}, lr=args.lr)

    data = np.load(f"data/forecast/pretrain_w{preset['window']}.npz")
    x = torch.tensor(data["x"])
    valid_length = torch.tensor(data["valid_length"])

    for step in range(1, args.steps + 1):
        idx = torch.randint(len(x), (args.batch,))
        values = pretrain_step(encoder, {"forecast": loss}, x[idx].to(device), valid_length[idx].to(device), main_opt, cms_opt)
        if step % 100 == 0:
            print(step, values)
        if step % 1000 == 0:
            max_horizon = preset["max_horizon"] * 8
            for name in ["m4_hourly_dataset", "tourism_monthly_dataset", "electricity_hourly_dataset", "traffic_hourly_dataset", "weather_dataset"]:
                scores = evaluate(forecaster, f"data/forecast/{name}_val.npz", horizon=max_horizon, context_len=preset["eval_context"], device=device)
                print(name, {model: {k: round(v, 3) for k, v in s.items()} for model, s in scores.items()})
        	

#     max_horizon = preset["max_horizon"] * 8
#     for name in ["m4_hourly_dataset", "tourism_monthly_dataset", "electricity_hourly_dataset",
#                  "traffic_hourly_dataset", "weather_dataset"]:
#         scores = evaluate(forecaster, f"data/forecast/{name}_val.npz", horizon=max_horizon,
#                           context_len=preset["eval_context"], device=device)
#         print(name, {model: {k: round(v, 3) for k, v in s.items()} for model, s in scores.items()})

if __name__ == "__main__":
    main()
