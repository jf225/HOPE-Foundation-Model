# Aggregates every `scale` consecutive time steps into one value (blocks of time steps are non-overlapping).
# scale = 1 leaves the data unchanged, 2 merges pairs, 3 merges triples, etc.
# Works on a single series (length,) or a batch of series (n_series, length).
# Missing values (nan) propagate: a block containing a nan becomes nan, so incomplete data is still dropped later by build_pretrain.

import io
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

# How each block of `scale` time steps is collapsed into one value
aggregation_methods = {
    "mean": np.mean,
    "sum": np.sum,
    "max": np.max,
    "min": np.min,
    "last": lambda blocks, axis: np.take(blocks, -1, axis=axis),
}

def aggregate_time_steps(x, scale, method="mean"):
    if int(scale) != scale or scale < 1:
        raise ValueError(f"scale must be a positive integer, got {scale}")
    if method not in aggregation_methods:
        raise ValueError(f"method must be one of {list(aggregation_methods)}, got {method}")
 
    scale = int(scale)
    x = np.asarray(x, dtype=np.float32)
    if scale == 1:
        return x
 
    length = x.shape[-1]
    n_blocks = length // scale
    if n_blocks == 0:
        return x[..., :0]
 
    x = x[..., length - n_blocks * scale:]
    blocks = x.reshape(*x.shape[:-1], n_blocks, scale)
    return aggregation_methods[method](blocks, axis=-1).astype(np.float32)