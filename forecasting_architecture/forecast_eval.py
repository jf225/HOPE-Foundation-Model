# Evaluation for the KairosHOPE forecasting model: naive and seasonal naive baselines, MASE and sMAPE
# The data files come from forecast_data.py. The model only forecasts up to its max horizon, so long horizon
# datasets are scored on the first `horizon` readings only, and the baselines are scored on exactly the same ones

import numpy as np
import torch


def naive_forecast(context, horizon):
    # Repeat the last reading. Padding is at the front, so the last column is always real
    return context[:, -1:].expand(-1, horizon)


def seasonal_naive_forecast(context, valid_length, horizon, season):
    # Repeat the last full season. Series with fewer real readings than a season fall back to naive
    steps = torch.arange(horizon, device=context.device) % season
    season_values = context[:, context.shape[1] - season + steps]
    return torch.where((valid_length >= season)[:, None], season_values, naive_forecast(context, horizon))


def mase(pred, y, scale):
    # Mean absolute scaled error per series, scale is the in sample seasonal naive error
    return (pred - y).abs().mean(dim=1) / scale


def smape(pred, y):
    return (200 * (pred - y).abs() / (pred.abs() + y.abs()).clamp_min(1e-8)).mean(dim=1)


@torch.no_grad()
def evaluate(forecaster, path, horizon=None, context_len=None, batch_size=256, device="cpu"):
    data = np.load(path)
    x = torch.tensor(data["x"], device=device)
    valid_length = torch.tensor(data["valid_length"], device=device)
    if context_len is not None:
        # Use only the most recent context_len readings (must match what the model and head were built for)
        x = x[:, -context_len:]
        valid_length = valid_length.clamp(max=context_len)
    y = torch.tensor(data["y"], device=device)
    scale = torch.tensor(data["scale"], device=device)
    season = int(data["season"])

    horizon = min(horizon or y.shape[1], y.shape[1])
    y = y[:, :horizon]

    preds = []
    for i in range(0, len(x), batch_size):
        preds.append(forecaster.forecast(x[i:i + batch_size], horizon, valid_length[i:i + batch_size]))
    preds = torch.cat(preds)

    candidates = {
        "model": preds,
        "naive": naive_forecast(x, horizon),
        "seasonal_naive": seasonal_naive_forecast(x, valid_length, horizon, season),
    }
    return {name: {"mase": mase(p, y, scale).mean().item(), "smape": smape(p, y).mean().item()}
            for name, p in candidates.items()}
