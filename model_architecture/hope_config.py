# All the settings for the model and for training
# The defaults match KairosHope and the runs we have done


import json
from dataclasses import dataclass, asdict, fields

import torch


@dataclass
class HopeConfig:
    # Settings for the HOPE block, these work for any kind of data
    dim: int = 128                  # size of every token
    memory_chunk_size: int = 8      # Titans updates its memory once every this many tokens

    # One CMS MLP per interval, the interval is how many steps that MLP waits between updates
    # Smallest first is the normal CMS, largest first is the inverted CMS
    cms_intervals: tuple = (1, 2, 4, 8, 16)
    cms_hidden_dims: tuple = (640,)

    # Adaptive gating lets pretraining search for better CMS intervals, up to max_cms_interval
    adaptive_gating: bool = False
    max_cms_interval: int = 64


@dataclass
class TimeSeriesConfig(HopeConfig):
    # The HOPE block settings plus the time series embedding settings
    series_length: int = 256        # longest series the model takes
    patch_length: int = 8           # readings in each patch

    @property
    def max_patches(self):
        return self.series_length // self.patch_length


@dataclass
class PretrainConfig:
    epochs: int = 50
    batch_size: int = 64            # KairosHope uses 128
    lr: float = 1e-4
    weight_decay: float = 1e-2      # KairosHope uses 1e-4
    mask_ratio: float = 0.4         # share of patches the rebuild loss hides
    seed: int = 0
    print_every: int = 500          # steps between progress lines, 0 turns them off

    # Adaptive gating only: steps between interval decisions (0 decides each time every CMS level has updated)
    # and how much lower the average loss has to be for a new interval to be kept, as a fraction
    gate_every: int = 250
    gate_tolerance: float = 0.0
    device: str | None = None       # None uses the GPU if there is one


@dataclass
class FinetuneConfig:
    batch_size: int = 16
    head_epochs: int = 15           # phase 1 only trains the head
    full_epochs: int = 30           # phase 2 trains everything
    head_lr: float = 1e-3
    head_weight_decay: float = 1e-3
    encoder_lr: float = 1e-5
    full_head_lr: float = 1e-4
    full_weight_decay: float = 1e-2
    min_lr: float = 1e-6            # learning rates go down to this by the end of each phase
    label_smoothing: float = 0.1
    dropout: float = 0.4            # dropout in the classification head
    seed: int = 0
    device: str | None = None


def pick_device(device=None):
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def save_config(config, path):
    with open(path, "w") as f:
        json.dump(asdict(config), f, indent=2)


def load_config(config_class, path):
    with open(path) as f:
        values = json.load(f)

    # json saves tuples as lists, so change them back
    tuple_fields = {f.name for f in fields(config_class) if isinstance(f.default, tuple)}
    values = {name: tuple(value) if name in tuple_fields else value for name, value in values.items()}
    return config_class(**values)
