# Config, build, save and load for the video encoder, mirroring TimeSeriesConfig / build_encoder / save_encoder
# in hope_config.py and hope_models.py. A model is saved as a .pt file of weights and a .json file of settings.

from dataclasses import dataclass
from pathlib import Path

import torch

from hope_config import HopeConfig, save_config, load_config
from hope_models import build_hope_block
from video_embed import VideoEncoder


@dataclass
class VideoConfig(HopeConfig):
    # The HOPE block settings plus the video embedding settings
    visual_dim: int = 768           # Swin-T features from extract_features.py
    audio_dim: int = 64             # MFCC mean + std from extract_features.py, 0 = visual only
    max_tokens: int = 128           # longest video the model takes, in timesteps (seconds at the default step)


def build_video_encoder(config=None):
    config = config or VideoConfig()
    hope = build_hope_block(config)          # ascending cms_intervals = normal CMS, descending = inverted CMS
    return VideoEncoder(hope, config.visual_dim, config.audio_dim, config.dim, config.max_tokens, config=config)


def save_video_encoder(encoder, path):
    # path has no extension, models/pretrained/video_baseline saves video_baseline.pt and video_baseline.json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), path.with_suffix(".pt"))
    save_config(encoder.config, path.with_suffix(".json"))


def load_video_encoder(path, device="cpu", load_weights=True):
    # load_weights=False builds the same architecture with fresh random weights (the "no pretraining" control)
    path = Path(path)
    encoder = build_video_encoder(load_config(VideoConfig, path.with_suffix(".json")))
    if load_weights:
        encoder.load_state_dict(torch.load(path.with_suffix(".pt"), map_location=device))
    return encoder.to(device)
