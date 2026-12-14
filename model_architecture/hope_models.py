# Builds the full models out of the team's HOPE block, CMS and classification head
# HopeEncoder and HopeModel work with any embedding and any head
# TimeSeriesEncoder and Classifier are the time series versions we train
# Models are saved as a .pt file of weights and a .json file of settings


from pathlib import Path

import torch
import torch.nn as nn

from hope_config import HopeConfig, TimeSeriesConfig, save_config, load_config
from hope_block import HopeBlock
from CMS_module_v2 import CMSOptimizer
from CMS_MLP_Inversion import CMS_Inverse, CMSOptimizer_Inverse
from CMS_Adaptive_Gating_1 import CMS_Adaptive, AdaptiveCMSOptimizer
from classification_head import HybridClassificationHead
from hope_timeseries import PatchEmbedding


class HopeEncoder(nn.Module):
    # An embedding that turns the input into tokens (batch, length, dim), then the HOPE block
    # The head reads the last token, so the embedding should put a summary token like CLS last
    def __init__(self, embed, hope, config=None):
        super().__init__()
        self.embed = embed
        self.hope = hope
        self.config = config

    def forward(self, x, store_mask=None):
        # store_mask is False for tokens the memory should skip, like padding
        return self.hope(self.embed(x), store_mask=store_mask)

    def tokens(self, x):
        return self(x)


class HopeModel(nn.Module):
    # An encoder with any output head, the head reads the last token
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x, *head_inputs):
        # head_inputs are any extra inputs the head takes along with the last token
        return self.head(self.encoder.tokens(x)[:, -1], *head_inputs)


class TimeSeriesEncoder(HopeEncoder):
    # RevIN, patches and a CLS token, with padding kept out of the memory
    def __init__(self, config, hope):
        super().__init__(PatchEmbedding(config.patch_length, config.max_patches, config.dim), hope, config)

    def forward(self, x, valid_length=None, hidden=None):
        tokens, targets = self.embed(x, valid_length, hidden)

        store_mask = None
        if valid_length is not None:
            store_mask = padding_mask(valid_length, tokens.shape[1], self.config.patch_length)

        output = self.hope(tokens, store_mask=store_mask)
        return output, targets

    def tokens(self, x):
        # The rebuild targets are only for pretraining
        output, _ = self(x)
        return output


def padding_mask(valid_length, num_tokens, patch_length):
    # True for real patches and CLS, False for padding at the front
    num_patches = num_tokens - 1
    token_ids = torch.arange(num_tokens, device=valid_length.device)
    return token_ids >= num_patches - valid_length[:, None] // patch_length


class Classifier(HopeModel):
    # The KairosHope classification head, with optional statistical features
    def __init__(self, encoder, num_classes, num_stat_features=0, dropout=0.4):
        head = HybridClassificationHead(encoder.hope.cms.dim, num_stat_features, num_classes, dropout)
        super().__init__(encoder, head)
        self.num_classes = num_classes
        self.num_stat_features = num_stat_features

    def forward(self, x, stat_features=None):
        cls = self.encoder.tokens(x)[:, -1]

        # The head always expects stat features, so give it an empty set when there are none
        if stat_features is None:
            stat_features = cls.new_zeros(len(x), 0)
        return self.head(cls, stat_features)


def build_hope_block(config=None):
    config = config or HopeConfig()
    intervals = list(config.cms_intervals)

    if intervals != sorted(intervals) and intervals != sorted(intervals, reverse=True):
        raise ValueError(f"cms_intervals {intervals} must go smallest to largest or largest to smallest")

    # HopeBlock only builds the normal CMS, so the inverted one is swapped in afterwards
    # The weight names match, so saved models load either way, but a new inverted model
    # starts from different random weights than building CMS_Inverse on its own would
    block = HopeBlock(dim=config.dim, chunk_sizes=sorted(intervals), hidden_dims=list(config.cms_hidden_dims),
                      memory_chunk_size=config.memory_chunk_size)
    if intervals != sorted(intervals):
        block.cms = CMS_Inverse(config.dim, list(config.cms_hidden_dims), intervals)

    # The adaptive CMS works with the intervals either way round, smallest or largest first
    if config.adaptive_gating:
        block.cms = CMS_Adaptive(config.dim, list(config.cms_hidden_dims), intervals)
    return block


def make_hope_optimizers(hope, task_modules, lr=1e-4, weight_decay=1e-2,
                         adapt_gates=False, gate_every=0, gate_tolerance=0.0, max_interval=None):
    # Copy of make_optimizers from hope_block.py that also handles the inverted CMS and weight decay

    # AdamW for everything outside the CMS, which is Titans plus the embedding and heads
    cms_params = {id(p) for p in hope.cms.parameters()}
    params = [p for p in hope.parameters() if id(p) not in cms_params]
    for module in task_modules:
        params += list(module.parameters())
    main_opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # The CMS optimizer only updates each level when it's due
    # With adaptive gating the intervals change during pretraining, either every gate_every steps or,
    # with gate_every 0, each time every level has updated. Fine-tuning never calls gates_step, so they stay fixed.
    if isinstance(hope.cms, CMS_Adaptive):
        paradigm = 0 if adapt_gates and gate_every == 0 else 1
        cms_opt = AdaptiveCMSOptimizer(hope.cms, lrs=lr, paradigm=paradigm, max_rate=max_interval,
                                       accept_tol=gate_tolerance, weight_decay=weight_decay)
    elif isinstance(hope.cms, CMS_Inverse):
        cms_opt = CMSOptimizer_Inverse(hope.cms, lrs=lr, weight_decay=weight_decay)
    else:
        cms_opt = CMSOptimizer(hope.cms, lrs=lr, weight_decay=weight_decay)
    return main_opt, cms_opt


def build_encoder(config=None):
    config = config or TimeSeriesConfig()
    return TimeSeriesEncoder(config, build_hope_block(config))


def save_encoder(encoder, path):
    # path has no extension, models/pretrained/baseline saves baseline.pt and baseline.json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), path.with_suffix(".pt"))
    save_config(encoder.config, path.with_suffix(".json"))


def load_encoder(path, device="cpu"):
    path = Path(path)
    encoder = build_encoder(load_config(TimeSeriesConfig, path.with_suffix(".json")))
    encoder.load_state_dict(torch.load(path.with_suffix(".pt"), map_location=device))
    return encoder.to(device)


def save_classifier(classifier, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "weights": classifier.state_dict(),
        "num_classes": classifier.num_classes,
        "num_stat_features": classifier.num_stat_features,
    }, path.with_suffix(".pt"))
    save_config(classifier.encoder.config, path.with_suffix(".json"))
