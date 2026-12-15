# Embed layer for the video-classification version of the HOPE model.
#
# Input is NOT raw pixels. It is a sequence of per-timestep features from frozen encoders
# (for example one visual vector and one audio vector per second), concatenated along the
# feature axis:  x = cat([visual (B, L, Fv), audio (B, L, Fa)], dim=-1)  ->  (B, L, Fv + Fa)
#
# It keeps the same contract as timeseries_embed.Embedding so the HopeBlock, the loss dict and
# pretrain_step() work unchanged:
#     tokens, targets = embedding(x, valid_length, hidden)
#   * padding is at the FRONT, valid_length counts real timesteps
#   * a CLS token goes on the END so the Titans memory reads it last
#   * positions are aligned to the END, so CLS and the last timestep always get the same position
#   * hidden (B, L) bool replaces tokens with the mask token
#
# Differences from the time-series version
#   * no RevIN (it removes per-series mean/scale, which is meaningless for embeddings): per-modality LayerNorm
#   * length is read from x, so a batch can be padded to its own longest video instead of a global maximum
#   * a modality whose features are exactly all-zero at a timestep is treated as MISSING and replaced by a
#     learned missing-modality embedding. This covers videos with no audio track, and lets the contrastive
#     loss do modality / frame dropout just by zeroing features.
#   * targets are stop-gradient, per-modality layer-normalised copies of the input features (for masked
#     feature modelling), shape (B, L, Fv + Fa)

import torch
import torch.nn as nn
import torch.nn.functional as F


def token_presence(x, visual_dim):
    # (B, L, F) -> two (B, L) bool tensors: is the visual / audio part of this timestep non-zero?
    # With audio_dim == 0 the audio slice is empty and has_audio is all False.
    has_visual = (x[..., :visual_dim] != 0).any(dim=-1)
    has_audio = (x[..., visual_dim:] != 0).any(dim=-1)
    return has_visual, has_audio


def padding_mask(valid_length, num_tokens):
    # For Titans' store_mask. True for real timesteps and CLS, False for padding.
    # (timeseries_pretraining.padding_mask divides by the patch size; here valid_length is already in tokens.)
    num_steps = num_tokens - 1
    token_ids = torch.arange(num_tokens, device=valid_length.device)
    return token_ids >= num_steps - valid_length[:, None]


class VideoEmbedding(nn.Module):
    def __init__(self, visual_dim, audio_dim=0, embed_dim=128, max_tokens=128):
        super().__init__()
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.embed_dim = embed_dim
        self.max_tokens = max_tokens

        # Per-modality normalisation and projection (summing two projections == projecting the concatenation)
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.visual_proj = nn.Linear(visual_dim, embed_dim)
        self.missing_visual = nn.Parameter(torch.randn(embed_dim) * 0.02)

        if audio_dim > 0:
            self.audio_norm = nn.LayerNorm(audio_dim)
            self.audio_proj = nn.Linear(audio_dim, embed_dim)
            self.missing_audio = nn.Parameter(torch.randn(embed_dim) * 0.02)

        # Learned tokens and positions, trained by the loss like any other weight
        self.cls_token = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.pad_token = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.positions = nn.Parameter(torch.randn(max_tokens + 1, embed_dim) * 0.02)

    def forward(self, x, valid_length=None, hidden=None):
        batch, length, feat = x.shape
        if feat != self.visual_dim + self.audio_dim:
            raise ValueError(f"expected {self.visual_dim + self.audio_dim} features, got {feat}")
        if length > self.max_tokens:
            raise ValueError(f"{length} timesteps exceeds max_tokens={self.max_tokens}; crop or subsample first")

        if valid_length is None:
            valid_length = torch.full((batch,), length, device=x.device)

        # Padding is at the front, so the real timesteps are the last valid_length ones
        is_real = torch.arange(length, device=x.device) >= length - valid_length[:, None]

        x_visual = x[..., :self.visual_dim]
        x_audio = x[..., self.visual_dim:]
        has_visual, has_audio = token_presence(x, self.visual_dim)

        tokens = torch.where(
            has_visual[:, :, None], self.visual_proj(self.visual_norm(x_visual)), self.missing_visual
        )
        if self.audio_dim > 0:
            tokens = tokens + torch.where(
                has_audio[:, :, None], self.audio_proj(self.audio_norm(x_audio)), self.missing_audio
            )

        # Padding gets its own token (and is kept out of the Titans memory by store_mask)
        tokens = torch.where(is_real[:, :, None], tokens, self.pad_token)

        # Timesteps hidden for pretraining become the mask token
        if hidden is not None:
            tokens = torch.where(hidden[:, :, None], self.mask_token, tokens)

        # CLS goes on the end so the memory reads it last
        cls = self.cls_token.expand(batch, 1, self.embed_dim)
        tokens = torch.cat([tokens, cls], dim=1)

        # End-aligned positions: the last length + 1 rows, so CLS always gets the same one
        tokens = tokens + self.positions[-(length + 1):]

        # Reconstruction targets: stop-gradient, normalised per modality, taken from the raw input
        targets = F.layer_norm(x_visual.detach(), (self.visual_dim,))
        if self.audio_dim > 0:
            targets = torch.cat([targets, F.layer_norm(x_audio.detach(), (self.audio_dim,))], dim=-1)

        return tokens, targets


class VideoEncoder(nn.Module):
    # Same shape as timeseries_pretraining.TimeSeriesEncoder, so make_pretraining_optimizers() and
    # pretrain_step() work on it as is (they only rely on the .embed and .hope attributes).
    # hope.dim must equal embed_dim.
    def __init__(self, hope, visual_dim, audio_dim=0, embed_dim=128, max_tokens=128, config=None):
        super().__init__()
        self.embed = VideoEmbedding(visual_dim, audio_dim, embed_dim, max_tokens)
        self.hope = hope
        self.config = config            # a video_models.VideoConfig, needed by save_video_encoder

    def forward(self, x, valid_length=None, hidden=None):
        tokens, targets = self.embed(x, valid_length, hidden)

        # padding should not be stored in the memory
        store_mask = None
        if valid_length is not None:
            store_mask = padding_mask(valid_length, tokens.shape[1])

        output = self.hope(tokens, store_mask=store_mask)
        return output, targets

    def tokens(self, x, valid_length=None):
        # Same convention as HopeEncoder.tokens, but takes valid_length so padding stays out of the memory
        return self(x, valid_length)[0]


# ---------------------------------------------------------------------------------------------
# Batching helper: encodes the front-padding convention in one place
# ---------------------------------------------------------------------------------------------

def fit_to_length(features, max_tokens, train):
    # features: (T, F). Longer than max_tokens: random contiguous window while training,
    # uniform subsample at evaluation (so the whole video is covered deterministically).
    # NOTE: a uniform subsample changes the effective seconds-per-token, which the learned positions
    # cannot know about. If many videos exceed max_tokens, consider also giving the head a log-duration feature.
    steps = features.shape[0]
    if steps > max_tokens:
        if train:
            start = int(torch.randint(0, steps - max_tokens + 1, (1,)))
            features = features[start:start + max_tokens]
        else:
            index = torch.linspace(0, steps - 1, max_tokens).round().long()
            features = features[index]
    return features


def collate_features(batch, max_tokens=128, train=True):
    # batch: list of (T_i, F) tensors, already concatenated [visual | audio] at a shared timestep rate.
    # Returns x (B, L, F) front-padded with zeros, and valid_length (B,), with L = the batch's longest video
    # (capped at max_tokens), so short videos do not pay for a global maximum length.
    fitted = [fit_to_length(item, max_tokens, train) for item in batch]
    length = max(item.shape[0] for item in fitted)
    feat = fitted[0].shape[1]

    x = fitted[0].new_zeros(len(fitted), length, feat)
    valid_length = torch.zeros(len(fitted), dtype=torch.long)
    for i, item in enumerate(fitted):
        x[i, length - item.shape[0]:] = item
        valid_length[i] = item.shape[0]
    return x, valid_length
