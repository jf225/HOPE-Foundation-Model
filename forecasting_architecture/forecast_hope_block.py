# HOPE block for forecasting
# Identical to hope_block.HopeBlock except for how the front padding that aligns Titans' chunks is chosen
#
# Titans only lets a token read memory written by EARLIER chunks, never by its own chunk. For forecasting the tokens that must
# see the whole context are the F query tokens, so we pad so the FIRST QUERY starts a chunk instead
#   extra = (-first_query_index) % memory_chunk_size
# (with first_query_index = length - 1 this is exactly the original (1 - length) % memory_chunk_size)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model_architecture"))

import torch
import torch.nn.functional as F

from hope_block import HopeBlock, make_optimizers   # make_optimizers is re-exported, it works unchanged


class ForecastHopeBlock(HopeBlock):
    def forward(self, tokens, store_mask=None, align_index=None):
        # store_mask (batch, length) bool, false for tokens Titans should not remember (padding and queries)
        # align_index is the position of the token that must start a chunk (default: the last token)
        batch, length, dim = tokens.shape
        if store_mask is None:
            store_mask = torch.ones(batch, length, dtype=torch.bool, device=tokens.device)
        if align_index is None:
            align_index = length - 1

        extra = (-align_index) % self.memory_chunk_size
        padded_tokens = F.pad(tokens, (0, 0, extra, 0))
        padded_mask = F.pad(store_mask, (extra, 0), value=False)

        memory_output, _ = self.titans(padded_tokens, store_mask=padded_mask)
        memory_output = memory_output[:, extra:]

        return self.cms(tokens + memory_output)
