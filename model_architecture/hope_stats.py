# The 20 statistical features for the statistical vector head, worked out with tsfeatures
# The first time a dataset needs them they're saved, so later runs just load them


from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from tsfeatures import (tsfeatures, acf_features, entropy, pacf_features, lumpiness, stability, flat_spots,
                        crossing_points, nonlinearity, unitroot_kpss, unitroot_pp, arch_stat, holt_parameters)

from hope_data import load_classification_series


# Named in the KairosHope paper
# It also names seasonal strength, but that needs a seasonal period and UCR series don't have one
paper_features = [
    "x_acf1", "x_acf10",            # autocorrelation of the series
    "diff1_acf1", "diff1_acf10",    # autocorrelation of the change between steps
    "diff2_acf1", "diff2_acf10",    # autocorrelation of the change in that change
    "entropy",                      # spectral entropy, high for noisy series and low for regular ones
]

# Our picks for the paper's "among others", every other tsfeatures feature that works on all 45 UCR datasets
our_features = [
    "x_pacf5", "diff1x_pacf5", "diff2x_pacf5",   # partial autocorrelation
    "lumpiness",                                 # whether the spread changes along the series
    "stability",                                 # whether the level drifts
    "flat_spots",                                # longest flat stretch
    "crossing_points",                           # how often it crosses its middle value
    "nonlinearity",                              # how far it is from a linear process
    "unitroot_kpss", "unitroot_pp",              # whether it settles around a level or wanders off
    "arch_lm",                                   # whether calm and jumpy stretches come in groups
    "alpha", "beta",                             # how fast exponential smoothing follows the level and trend
]

stat_features = paper_features + our_features

feature_functions = [acf_features, entropy, pacf_features, lumpiness, stability, flat_spots, crossing_points,
                     nonlinearity, unitroot_kpss, unitroot_pp, arch_stat, holt_parameters]


def series_features(series):
    # series is a list of 1D arrays that can be different lengths
    # Returns one row per series and one column per feature in stat_features
    rows = [pd.DataFrame({"unique_id": i, "ds": np.arange(len(s)), "y": np.asarray(s, dtype=np.float64)})
            for i, s in enumerate(series)]

    # freq=1 because UCR series have no seasonal period, and tsfeatures warns a lot on short or flat series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = tsfeatures(pd.concat(rows, ignore_index=True), freq=1, features=feature_functions)

    table = table.sort_values("unique_id")
    return table[stat_features].to_numpy(dtype=np.float32)


def load_stat_features(ucr_path, saved_folder):
    # Returns the train and test features for one UCR dataset, saved in saved_folder under the same file name
    saved_path = Path(saved_folder) / Path(ucr_path).name
    if saved_path.exists():
        saved = np.load(saved_path)
        if list(saved["names"]) == stat_features:
            return saved["train"], saved["test"]

    train, _, test, _ = load_classification_series(ucr_path)
    features = series_features(train + test)
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(saved_path, train=features[:len(train)], test=features[len(train):], names=np.array(stat_features))
    return features[:len(train)], features[len(train):]


def standardize(train_features, test_features, limit=5.0):
    # Scales each feature by its training mean and spread, and uses the same numbers on the test features
    # Missing values become 0 and anything past 5 either way is clipped
    mean = np.nan_to_num(np.nanmean(train_features, axis=0))
    spread = np.nanstd(train_features, axis=0)

    # Features that never change or are always missing would divide by 0 or nan
    spread[np.isnan(spread) | (spread == 0)] = 1.0

    def scale(features):
        z = (features - mean) / spread
        z = np.nan_to_num(z, nan=0.0, posinf=limit, neginf=-limit)
        return np.clip(z, -limit, limit).astype(np.float32)

    return scale(train_features), scale(test_features)
