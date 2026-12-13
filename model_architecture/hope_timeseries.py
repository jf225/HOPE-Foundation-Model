# Same as timeseries_embed.py and masked_rebuild_loss.py but the patch length, number of patches
# and token size are settings instead of being fixed at 8, 32 and 128


import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    # RevIN, patches to tokens, pad and mask tokens, CLS on the end, then positions
    def __init__(self, patch_length=8, num_patches=32, dim=128):
        super().__init__()
        self.patch_length = patch_length
        self.dim = dim

        # RevIN's learned scale and shift
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))

        # Turns each patch of readings into one token
        self.patch_to_token = nn.Linear(patch_length, dim)

        # Same order as Embedding so the same seed gives the same weights
        self.cls_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.pad_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.positions = nn.Parameter(torch.randn(num_patches + 1, dim) * 0.02)

    def revin(self, x, is_real):
        # Mean and spread come from the real readings only
        count = is_real.sum(dim=1, keepdim=True)
        mean = (x * is_real).sum(dim=1, keepdim=True) / count
        var = ((x - mean) ** 2 * is_real).sum(dim=1, keepdim=True) / count
        return (x - mean) / torch.sqrt(var + 1e-5) * is_real

    def forward(self, x, valid_length=None, hidden=None):
        batch, length = x.shape
        num_patches = length // self.patch_length
        if num_patches + 1 > len(self.positions):
            raise ValueError(f"a series of {length} readings is too long for this embedding")

        if valid_length is None:
            valid_length = torch.full((batch,), length, device=x.device)

        # Padding is at the front, so the real readings are the last valid_length ones
        is_real = (torch.arange(length, device=x.device) >= length - valid_length[:, None]).float()

        normalized = self.revin(x, is_real)
        targets = normalized.view(batch, num_patches, self.patch_length)

        tokens = self.patch_to_token(targets * self.scale + self.shift)

        # Padding fills whole patches, so checking each patch's first reading is enough
        patch_is_real = is_real[:, ::self.patch_length] > 0
        tokens = torch.where(patch_is_real[:, :, None], tokens, self.pad_token)

        # Patches hidden for pretraining become the mask token
        if hidden is not None:
            tokens = torch.where(hidden[:, :, None], self.mask_token, tokens)

        # CLS goes on the end so the memory reads it last
        cls = self.cls_token.expand(batch, 1, self.dim)
        tokens = torch.cat([tokens, cls], dim=1)

        # Use the last positions so CLS always gets the same one
        tokens = tokens + self.positions[-(num_patches + 1):]

        return tokens, targets


def pick_hidden_patches(valid_length, num_patches, patch_length, ratio=0.4):
    # Hides the same share of real patches as pick_hidden_patches in masked_rebuild_loss.py,
    # but for the whole batch at once instead of one window at a time
    real_patches = valid_length // patch_length
    patch_ids = torch.arange(num_patches, device=valid_length.device)
    is_real = patch_ids >= num_patches - real_patches[:, None]

    # Random scores for real patches, padding gets 2 so it always sorts after them (rand is below 1)
    scores = torch.rand(len(valid_length), num_patches, device=valid_length.device)
    scores[~is_real] = 2.0

    # Sorting twice gives each patch its rank, then the lowest ranked patches are hidden
    rank = scores.argsort(dim=1).argsort(dim=1)
    num_hidden = (real_patches * ratio).round()
    return rank < num_hidden[:, None]


class PatchRebuildLoss(nn.Module):
    # Squared error on the hidden readings only, called as loss(encoder, x, valid_length)
    def __init__(self, dim=128, patch_length=8, ratio=0.4):
        super().__init__()
        self.patch_length = patch_length
        self.ratio = ratio

        # Turns each output token back into a patch of readings
        self.rebuild_head = nn.Linear(dim, patch_length)

    def forward(self, encoder, x, valid_length=None):
        if valid_length is None:
            valid_length = torch.full((len(x),), x.shape[1], device=x.device)
        num_patches = x.shape[1] // self.patch_length

        hidden = pick_hidden_patches(valid_length, num_patches, self.patch_length, self.ratio)
        output, targets = encoder(x, valid_length, hidden)

        # Guess each patch from its output token, the last token is CLS so it's left out
        guesses = self.rebuild_head(output[:, :-1])

        errors = ((guesses - targets) ** 2) * hidden[:, :, None]
        return errors.sum() / (hidden.sum() * self.patch_length)
