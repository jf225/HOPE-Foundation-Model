# Forecasting loss for the KairosHOPE model, a drop in module for timeseries_pretraining.pretrain_step
#   loss = ForecastLoss(head)(encoder, x, valid_length)
#
# Works on the same padded windows as the masked rebuild pretraining. The last F patches of each window become the
# target and everything before them is the context, so the context is a plain input and its normalization
# statistics cannot see the target. F is drawn once per batch from horizon_patches (all rows need the same shape)
# Like MaskedRebuildLoss, the module owns the head, so the head trains through make_pretraining_optimizers

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from forecast_embed import patch


class ForecastLoss(nn.Module):
    def __init__(self, head, horizon_patches=(8,), min_context_patches=4, loss="huber", quantiles=None):
        super().__init__()
        self.head = head
        self.horizon_patches = tuple(horizon_patches)
        self.min_context_patches = min_context_patches
        self.loss = loss
        self.quantiles = quantiles

        if quantiles is not None:
            if len(quantiles) != head.n_out:
                raise ValueError(f"head.n_out is {head.n_out} but {len(quantiles)} quantiles were given")
            self.register_buffer("q", torch.tensor(quantiles, dtype=torch.float32))
        elif head.n_out != 1:
            raise ValueError("a point loss needs head.n_out == 1")

    def score(self, pred, target):
        # pred (batch, horizon, n_out), target (batch, horizon), both in normalized space
        if self.quantiles is not None:
            error = target[:, :, None] - pred
            return torch.maximum(self.q * error, (self.q - 1) * error).mean()
        pred = pred.squeeze(-1)
        if self.loss == "mae":
            return F.l1_loss(pred, target)
        if self.loss == "huber":
            return F.smooth_l1_loss(pred, target)
        return F.mse_loss(pred, target)

    def forward(self, encoder, x, valid_length):
        horizon_patches = random.choice(self.horizon_patches)
        horizon = horizon_patches * patch

        # The target must be real readings and the context needs a minimum number of real patches
        keep = valid_length >= horizon + self.min_context_patches * patch
        if not keep.any():
            return torch.zeros((), device=x.device, requires_grad=True)
        x, valid_length = x[keep], valid_length[keep]

        context, target = x[:, :-horizon], x[:, -horizon:]
        pred, info = encoder.predict_normalized(self.head, context, horizon_patches, valid_length - horizon)

        # Score in the context's normalized space so every series counts on the same scale
        target = (target - info.mean) / info.std
        return self.score(pred, target)
