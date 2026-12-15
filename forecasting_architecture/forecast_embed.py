# Embed layer for the KairosHOPE timeseries FORECASTING version of the model
# Differences from timeseries_embed.py (classification / pretraining version):
#   - Takes only the CONTEXT. The future is never in x, so nothing about it can leak into the normalization
#   - RevIN mean and std come from the real context readings only and are RETURNED so forecasts can be
#     converted back to the original scale
#   - No CLS token. Instead F query tokens are appended after the context (they reuse the mask token, so a
#     pretrained mask token can be loaded) and the head reads the forecast from them
#   - Positions are relative to the forecast origin: context patches count backwards from it, queries forwards,
#     so the last context patch has the same position no matter how long the horizon is
#   - Optional summary statistics (mean, std, last value) are projected and added to the query tokens


import math
from dataclasses import dataclass

import torch
import torch.nn as nn


patch = 8
embed_dim = 128


@dataclass
class ContextInfo:
    # Everything the model and the head need to know about the context besides the tokens
    mean: torch.Tensor          # (batch, 1) mean of the real context readings
    std: torch.Tensor           # (batch, 1) spread of the real context readings (never below sqrt(eps))
    last_z: torch.Tensor        # (batch, 1) last context reading in normalized space
    ctx_real: torch.Tensor      # (batch, num_context_patches) bool, False for front padding
    num_context_patches: int    # includes padding patches
    num_query_patches: int

    def stat_features(self):
        # Scale-free summary of the original scale: signed log mean, log std, and the last normalized reading
        log_mean = torch.sign(self.mean) * torch.log1p(self.mean.abs())
        return torch.cat([log_mean, torch.log(self.std), self.last_z], dim=1)

    def denormalize(self, pred_norm):
        # pred_norm (batch, horizon) or (batch, horizon, n_out) -> original scale
        mean, std = self.mean, self.std
        if pred_norm.dim() == 3:
            mean, std = mean.unsqueeze(-1), std.unsqueeze(-1)
        return pred_norm * std + mean


class ForecastEmbedding(nn.Module):
    def __init__(self, max_context_patches=32, max_horizon_patches=8, use_stats=False, eps=1e-5):
        super().__init__()
        self.max_context_patches = max_context_patches
        self.max_horizon_patches = max_horizon_patches
        self.eps = eps

        # RevIN's learnable scale and shift (applied to the normalized input, as in the original)
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))

        # Turns each patch of 8 readings into a token of 128 numbers
        self.patch_to_token = nn.Linear(patch, embed_dim)

        # Same names as the classification embedding so those weights can be warm-started
        self.pad_token = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(embed_dim) * 0.02)   # used as the forecast query

        # Slots [0, max_context) are context offsets counted back from the origin (last context patch is
        # slot max_context - 1). Slots [max_context, max_context + max_horizon) are query offsets.
        self.positions = nn.Parameter(torch.randn(max_context_patches + max_horizon_patches, embed_dim) * 0.02)

        self.stat_proj = nn.Linear(3, embed_dim) if use_stats else None

    def normalize(self, x, is_real):
        # Mean and spread come from the real context readings only
        count = is_real.sum(dim=1, keepdim=True).clamp_min(1)
        mean = (x * is_real).sum(dim=1, keepdim=True) / count
        var = ((x - mean) ** 2 * is_real).sum(dim=1, keepdim=True) / count
        std = torch.sqrt(var + self.eps)
        # A flat context normalizes to zeros and std is tiny, so the forecast comes back as ~the flat level
        return (x - mean) / std * is_real, mean, std

    def forward(self, context, horizon_patches, valid_length=None):
        # context (batch, length) with front padding, valid_length (batch,) counts the real readings
        if horizon_patches > self.max_horizon_patches:
            raise ValueError(f"horizon_patches {horizon_patches} > max_horizon_patches {self.max_horizon_patches}")

        # Keep the most recent whole patches the model has positions for, dropping the oldest readings
        keep = min(context.shape[1] // patch, self.max_context_patches) * patch
        context = context[:, context.shape[1] - keep:]
        batch, length = context.shape
        num_ctx = length // patch

        if valid_length is None:
            valid_length = torch.full((batch,), length, device=context.device)
        # Only whole real patches count, a partial oldest patch is treated as padding
        valid_length = torch.clamp(valid_length, max=length) // patch * patch

        # Padding is at the front, so the real readings are the last valid_length ones
        is_real = (torch.arange(length, device=context.device) >= length - valid_length[:, None]).to(context.dtype)

        normalized, mean, std = self.normalize(context, is_real)
        patches = normalized.view(batch, num_ctx, patch)
        tokens = self.patch_to_token(patches * self.scale + self.shift)

        # Padding fills whole patches, so checking each patch's first reading is enough
        ctx_real = is_real[:, ::patch] > 0
        tokens = torch.where(ctx_real[:, :, None], tokens, self.pad_token)

        queries = self.mask_token.expand(batch, horizon_patches, embed_dim)
        info = ContextInfo(mean=mean, std=std, last_z=normalized[:, -1:], ctx_real=ctx_real,
                           num_context_patches=num_ctx, num_query_patches=horizon_patches)

        if self.stat_proj is not None:
            queries = queries + self.stat_proj(info.stat_features())[:, None, :]

        tokens = torch.cat([tokens, queries], dim=1)

        max_ctx = self.max_context_patches
        slots = torch.cat([torch.arange(max_ctx - num_ctx, max_ctx, device=context.device),
                           torch.arange(max_ctx, max_ctx + horizon_patches, device=context.device)])
        return tokens + self.positions[slots], info

    @torch.no_grad()
    def init_from_classification_embedding(self, old_state):
        # Warm start from a state_dict of timeseries_embed.Embedding (pretrained with 32 patches + CLS)
        for name in ["scale", "shift", "pad_token", "mask_token"]:
            getattr(self, name).copy_(old_state[name])
        self.patch_to_token.weight.copy_(old_state["patch_to_token.weight"])
        self.patch_to_token.bias.copy_(old_state["patch_to_token.bias"])

        # Old slots 0..N-1 were patches counted back from the end (CLS was slot N), same idea as ours
        old_positions = old_state["positions"]
        old_patches = old_positions.shape[0] - 1
        usable = min(old_patches, self.max_context_patches)
        self.positions[self.max_context_patches - usable:self.max_context_patches] = old_positions[old_patches - usable:old_patches]

        # The old CLS slot sat right after the last patch, which is where the first query now sits
        self.positions[self.max_context_patches:] = old_positions[old_patches]


def horizon_to_patches(horizon):
    # Horizons that are not a multiple of the patch size get rounded up and truncated afterwards
    return math.ceil(horizon / patch)
