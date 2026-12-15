# Forecast heads for the KairosHOPE forecasting model
# Every head is called as head(ctx_out, q_out, ctx_real) and returns (batch, horizon, n_out) in NORMALIZED space
#   ctx_out  (batch, num_context_patches, dim)  HOPE output at the context tokens
#   q_out    (batch, num_query_patches, dim)    HOPE output at the query tokens
#   ctx_real (batch, num_context_patches) bool  False for front padding
# n_out is 1 for point forecasts, or the number of quantiles for probabilistic forecasts

import torch
import torch.nn as nn

from forecast_embed import patch, embed_dim


class QueryPatchHead(nn.Module):
    # Each query token becomes 8 readings through one linear layer, which is the forecasting analogue of
    # MaskedRebuildLoss.rebuild_head. Handles any horizon up to the embedding's max_horizon_patches
    def __init__(self, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.proj = nn.Linear(embed_dim, patch * n_out)

    def forward(self, ctx_out, q_out, ctx_real):
        batch, num_queries, _ = q_out.shape
        return self.proj(q_out).reshape(batch, num_queries * patch, self.n_out)


class FlattenHead(nn.Module):
    # PatchTST style: every context output is flattened and one linear layer produces the whole horizon
    # Fixed context and horizon length, and many parameters (num_context * 128 * horizon)
    def __init__(self, num_context_patches, num_query_patches, n_out=1, dropout=0.1):
        super().__init__()
        self.num_context_patches = num_context_patches
        self.num_query_patches = num_query_patches
        self.n_out = n_out
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(num_context_patches * embed_dim, num_query_patches * patch * n_out)

    def forward(self, ctx_out, q_out, ctx_real):
        batch, num_ctx, _ = ctx_out.shape
        if num_ctx != self.num_context_patches or q_out.shape[1] != self.num_query_patches:
            raise ValueError("FlattenHead needs a fixed context and horizon length")
        flat = (ctx_out * ctx_real[:, :, None]).reshape(batch, -1)   # padding contributes zeros
        return self.proj(self.dropout(flat)).reshape(batch, self.num_query_patches * patch, self.n_out)


class CrossAttentionHead(nn.Module):
    # Query outputs attend over the context outputs, so a forecast patch can look up the exact context patches
    # it needs (for example one season ago) instead of relying only on the compressed memory read
    # Handles variable context and horizon. Needs at least one real context patch per series
    def __init__(self, n_out=1, num_heads=4, dropout=0.0):
        super().__init__()
        self.n_out = n_out
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.proj = nn.Linear(embed_dim, patch * n_out)

    def forward(self, ctx_out, q_out, ctx_real):
        batch, num_queries, _ = q_out.shape
        keys = self.norm_kv(ctx_out)
        attended, _ = self.attn(self.norm_q(q_out), keys, keys, key_padding_mask=~ctx_real, need_weights=False)
        return self.proj(q_out + attended).reshape(batch, num_queries * patch, self.n_out)
