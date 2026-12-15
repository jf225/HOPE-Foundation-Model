# Data pipeline for the KairosHOPE FORECASTING version of the model
# Replaces build_pretrain() from download_data.py for forecasting. Run download_data.py's download step first
# (this file only reads data/raw/monash/*.tsf, it does not import download_data because that file downloads on import)
#
# Temporal split per series, with H the dataset's forecast horizon:
#   [ ............ pretrain windows ............ | validation target (H) | test target (H) ]
# Here pretraining only ever sees series[:-2H], and the validation and test targets are untouched
#
# Outputs (data/forecast/)
#   pretrain_w{window}.npz        x (N, window) front padded, valid_length (N,)
#   {dataset}_{val|test}.npz      x (N, context_len), valid_length, y (N, H), scale (N,) MASE denominator, season, horizon

import argparse
from pathlib import Path

import numpy as np


patch = 8
min_length = 64

folder_path = Path("data") / "raw"
out_folder = Path("data") / "forecast"

monash_datasets = ["m4_hourly_dataset", "tourism_monthly_dataset", "electricity_hourly_dataset",
                   "traffic_hourly_dataset", "weather_dataset"]

# Fallbacks when a .tsf header has no @horizon.
default_horizon = {"m4_hourly_dataset": 48, "tourism_monthly_dataset": 24, "electricity_hourly_dataset": 168,
                   "traffic_hourly_dataset": 168, "weather_dataset": 30}

# Seasonal period in readings for each Monash @frequency, used by seasonal naive and the MASE denominator
frequency_to_season = {"half_hourly": 48, "hourly": 24, "daily": 7, "weekly": 52, "monthly": 12, "quarterly": 4, "yearly": 1}


def read_tsf(path):
    # Returns the series and the header fields (frequency, horizon) that download_data.read_data_lines skips
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    meta = {}
    data_start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "@data":
            data_start = i + 1
            break
        parts = stripped.split()
        if len(parts) == 2 and parts[0] in ("@frequency", "@horizon"):
            meta[parts[0][1:]] = parts[1].strip('"')

    series = []
    for line in lines[data_start:]:
        if line.strip():
            values = line.split(":")[-1].replace("?", "nan").split(",")
            series.append(np.array(values, dtype=np.float32))
    return series, meta


def sliding_windows(series, window, stride):
    # Windows end at the most recent reading and step back by stride. The oldest part that no longer fills a window
    # is kept if it is long enough, cut to a whole number of patches
    windows = []
    end = len(series)
    while end >= window:
        windows.append(series[end - window:end])
        end -= stride

    leftover = end // patch * patch
    if leftover >= min_length:
        windows.append(series[end - leftover:end])
    return windows


def build_pretrain(window, stride):
    x, valid_length = [], []
    for name in monash_datasets:
        series_list, meta = read_tsf(folder_path / "monash" / f"{name}.tsf")
        horizon = int(meta.get("horizon", default_horizon[name]))

        for series in series_list:
            # Never let pretraining see the validation or test targets
            for w in sliding_windows(series[:-2 * horizon], window, stride):
                # Skip windows with missing values or no change at all, same rule as download_data.py
                if np.isnan(w).any() or w.max() == w.min():
                    continue
                x.append(np.pad(w, (window - len(w), 0)))
                valid_length.append(len(w))

    out_folder.mkdir(parents=True, exist_ok=True)
    np.savez(out_folder / f"pretrain_w{window}.npz", x=np.array(x, dtype=np.float32),
             valid_length=np.array(valid_length))
    print(f"pretrain: {len(x)} windows")


def build_eval(name, split, context_len):
    # Target = last H readings (test) or the H before them (val). Context = the history right before the target
    series_list, meta = read_tsf(folder_path / "monash" / f"{name}.tsf")
    horizon = int(meta.get("horizon", default_horizon[name]))
    season = frequency_to_season.get(meta.get("frequency", ""), 1)
    offset = 0 if split == "test" else horizon

    x, valid_length, y, scale = [], [], [], []
    for series in series_list:
        end = len(series) - offset
        history, target = series[:end - horizon], series[end - horizon:end]
        context = history[-context_len:]
        real = len(context) // patch * patch
        if real < min_length or np.isnan(target).any() or np.isnan(context).any():
            continue

        # MASE denominator: in sample seasonal naive error over the whole history before the target
        m = season if len(history) > season else 1
        denominator = np.nanmean(np.abs(history[m:] - history[:-m]))
        if not denominator > 0:
            continue

        context = context[len(context) - real:]
        x.append(np.pad(context, (context_len - real, 0)))
        valid_length.append(real)
        y.append(target)
        scale.append(denominator)

    out_folder.mkdir(parents=True, exist_ok=True)
    np.savez(out_folder / f"{name}_{split}.npz", x=np.array(x, dtype=np.float32), valid_length=np.array(valid_length),
             y=np.array(y, dtype=np.float32), scale=np.array(scale, dtype=np.float32), season=season, horizon=horizon)
    print(f"{name} {split}: {len(x)} series, horizon {horizon}, season {season}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=256, help="pretraining window (context + horizon) in readings")
    parser.add_argument("--stride", type=int, default=128, help="step between overlapping windows")
    parser.add_argument("--context-len", type=int, default=None, help="evaluation context, default window - 64")
    args = parser.parse_args()

    context_len = args.context_len or args.window - 64
    build_pretrain(args.window, args.stride)
    for name in monash_datasets:
        for split in ("val", "test"):
            build_eval(name, split, context_len)
