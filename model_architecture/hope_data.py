# Loads the data made by download_data.py, the Monash windows in pretrain.npz and one file per UCR dataset


from pathlib import Path

import numpy as np


def load_pretraining_data(path):
    # x is one window of readings per row, valid_length is how many of them are real
    data = np.load(path)
    return data["x"], data["valid_length"]


def load_classification_series(path):
    # Returns (train series, y_train, test series, y_test) with only the real readings of each series
    data = np.load(Path(path))

    # The UCR files in the repo pad every series to 256 readings at the front
    # and keep the real lengths in len_train and len_test
    if "X_train" in data:
        train = [row[len(row) - n:] for row, n in zip(data["X_train"], data["len_train"])]
        test = [row[len(row) - n:] for row, n in zip(data["X_test"], data["len_test"])]
        return train, data["y_train"], test, data["y_test"]

    # Files saved by download_data.py have no padding
    return list(data["x_train"]), data["y_train"], list(data["x_test"]), data["y_test"]


def load_classification_data(path, patch_length=8):
    # Same series with the oldest readings dropped so they fill whole patches, like download_data.py does
    train, y_train, test, y_test = load_classification_series(path)

    def trimmed(series):
        x = np.array(series, dtype=np.float32)
        return x[:, x.shape[1] % patch_length:]

    return trimmed(train), y_train, trimmed(test), y_test
