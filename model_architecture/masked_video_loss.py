# Masked feature modelling for video: the video counterpart of masked_rebuild_loss.py.
#
#   pick_hidden_spans   vectorized replacement for pick_hidden_patches (no per-sample Python loop)
#   MaskedFeatureLoss   hides spans of timesteps and regresses the (frozen) features of the hidden ones
#
# Why contiguous spans: Titans only lets a token read memory written by EARLIER chunks, so a hidden token
# can use left context only. Hiding isolated timesteps would be a near-trivial "copy the previous second"
# task; hiding spans of several timesteps forces the model to carry information forward through the memory.

import torch
import torch.nn as nn
import torch.nn.functional as F

from video_embed import token_presence


def pick_hidden_spans(valid_length, length, ratio=0.4, span_len=4):
    """
    Returns hidden: (B, length) bool, True for timesteps to hide.

    valid_length : (B,) real timesteps per video, padding at the FRONT (real ones are the last n)
    length       : padded length L of the batch
    ratio        : fraction of each video's spans to hide (the hidden fraction of TIMESTEPS is only
                   approximately this, because the first and last spans can be partial)
    span_len     : int, or (low, high) to draw one span length per call (shared by the batch)

    Guarantees: padding is never hidden; any video with >= 2 real timesteps gets at least one hidden
    and at least one visible span; videos with 0 or 1 real timesteps hide nothing.
    Each video gets a random grid offset, so span boundaries are not always aligned to the first timestep.
    """
    device = valid_length.device
    batch = valid_length.shape[0]
    if ratio <= 0:
        return torch.zeros(batch, length, dtype=torch.bool, device=device)

    if isinstance(span_len, (tuple, list)):
        low, high = span_len
        span_max = int(torch.randint(low, high + 1, (1,)))
    else:
        span_max = int(span_len)

    n = valid_length.clamp(min=0, max=length)                                  # (B,) real timesteps
    # Per-video span length, shrunk for short videos so that there are always >= 2 spans when n >= 2
    span = torch.clamp((n + 1) // 2, min=1, max=span_max)                      # (B,)
    offset = (torch.rand(batch, device=device) * span).long()                  # (B,) in [0, span)

    # Index of each timestep among the real ones (negative = padding), then its span id
    real_index = torch.arange(length, device=device)[None, :] - (length - n)[:, None]   # (B, L)
    is_real = real_index >= 0
    span_id = (real_index.clamp(min=0) + offset[:, None]) // span[:, None]              # (B, L)
    num_spans = (n + offset + span - 1) // span                                         # (B,) ceil; <= n <= L

    # Choose k spans per video uniformly at random: rank random scores, valid spans first
    scores = torch.rand(batch, length, device=device)
    valid_span = torch.arange(length, device=device)[None, :] < num_spans[:, None]
    scores = scores.masked_fill(~valid_span, float("inf"))
    rank = scores.argsort(dim=1).argsort(dim=1)                                         # (B, L)

    k = torch.round(ratio * num_spans.float()).long()
    k = torch.minimum(k.clamp(min=1), num_spans - 1).clamp(min=0)                       # >= 1 hidden, >= 1 visible
    chosen = rank < k[:, None]                                                          # (B, L) per span id

    return chosen.gather(1, span_id) & is_real


class MaskedFeatureLoss(nn.Module):
    # Pretraining loss called as loss(encoder, x, valid_length) and returns one number.
    # encoder must be a VideoEncoder (or anything with the same (x, valid_length, hidden) -> (output, targets)
    # contract). Each modality is scored separately and averaged, so the larger one does not dominate, and a
    # timestep where a modality is missing contributes nothing for that modality.
    def __init__(self, visual_dim, audio_dim=0, embed_dim=128, ratio=0.4, span_len=(2, 6), kind="cosine"):
        super().__init__()
        if kind not in ("cosine", "smooth_l1"):
            raise ValueError("kind must be 'cosine' or 'smooth_l1'")
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.ratio = ratio
        self.span_len = span_len
        self.kind = kind

        # Turns each output token back into the features of one timestep
        self.rebuild_head = nn.Linear(embed_dim, visual_dim + audio_dim)

    def per_token(self, guess, target):
        if self.kind == "cosine":
            return 1.0 - F.cosine_similarity(guess, target, dim=-1)
        return F.smooth_l1_loss(guess, target, reduction="none").mean(dim=-1)

    def forward(self, encoder, x, valid_length):
        batch, length, _ = x.shape
        hidden = pick_hidden_spans(valid_length, length, self.ratio, self.span_len)
        output, targets = encoder(x, valid_length, hidden)
        guesses = self.rebuild_head(output[:, :-1])                       # drop the CLS output

        has_visual, has_audio = token_presence(x, self.visual_dim)
        parts = [(slice(0, self.visual_dim), has_visual)]
        if self.audio_dim > 0:
            parts.append((slice(self.visual_dim, None), has_audio))

        terms = []
        for features, present in parts:
            chosen = hidden & present
            if chosen.any():
                terms.append(self.per_token(guesses[..., features][chosen], targets[..., features][chosen]).mean())

        if not terms:                       # nothing hideable in this batch (all videos too short)
            return output.sum() * 0.0
        return sum(terms) / len(terms)
