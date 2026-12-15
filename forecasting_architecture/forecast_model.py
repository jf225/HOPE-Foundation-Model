# Encoder and inference wrapper for the KairosHOPE forecasting model
#
# ForecastEncoder has the same attribute names as timeseries_pretraining.TimeSeriesEncoder (.embed, .hope), so
# make_pretraining_optimizers and pretrain_step can be reused unchanged. The head lives in the loss module
# (like MaskedRebuildLoss.rebuild_head), so it trains through the same optimizers.

import torch
import torch.nn as nn

from forecast_embed import ForecastEmbedding, horizon_to_patches, patch


class ForecastEncoder(nn.Module):
    def __init__(self, hope, embed=None, residual=True):
        super().__init__()
        self.embed = embed if embed is not None else ForecastEmbedding()
        self.hope = hope

        # residual=True: the head predicts the change from the last context reading (in normalized space)
        # instead of the level itself, so "repeat the last value" is the starting point
        self.residual = residual

    def encode(self, context, horizon_patches, valid_length=None):
        tokens, info = self.embed(context, horizon_patches, valid_length)
        batch = tokens.shape[0]
        num_ctx = info.num_context_patches

        # Padding and queries should not be written into the memory
        store_mask = torch.cat([info.ctx_real, torch.zeros(batch, horizon_patches, dtype=torch.bool, device=tokens.device)], dim=1)

        # The first query must start a Titans chunk so it can read every context token
        output = self.hope(tokens, store_mask=store_mask, align_index=num_ctx)
        return output[:, :num_ctx], output[:, num_ctx:], info

    def predict_normalized(self, head, context, horizon_patches, valid_length=None):
        # Returns the forecast in normalized space (batch, horizon, n_out) plus the info needed to undo it
        ctx_out, q_out, info = self.encode(context, horizon_patches, valid_length)
        pred = head(ctx_out, q_out, info.ctx_real)
        if self.residual:
            pred = pred + info.last_z[:, :, None]
        return pred, info


class Forecaster(nn.Module):
    # Encoder + head, forecasting in the original scale
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    @torch.no_grad()
    def forecast(self, context, horizon, valid_length=None):
        # context (batch, length) with front padding, horizon in readings (does not need to be a multiple of 8)
        # Returns (batch, horizon), or (batch, horizon, n_out) for a probabilistic head
        was_training = self.training
        self.eval()
        # A fixed horizon head (FlattenHead) always forecasts its own length, which is then cut down to the request
        patches = max(horizon_to_patches(horizon), getattr(self.head, "num_query_patches", 0))
        pred_norm, info = self.encoder.predict_normalized(self.head, context, patches, valid_length)
        self.train(was_training)

        pred = info.denormalize(pred_norm)[:, :horizon]
        return pred.squeeze(-1) if pred.shape[-1] == 1 else pred
