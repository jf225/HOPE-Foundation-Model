# HOPE-Foundation-Model

Package implementation:

```
pip install hope-fm
```

```python
import torch.nn as nn
import hope_fm

model = nn.Sequential(
    nn.Linear(10, 128),                      # your input layer
    hope_fm.build_hope_block(dim=128),       # the HOPE block
    nn.Linear(128, 3),                       # your output layer
)
optimizer = hope_fm.HopeOptimizer(model, lr=1e-4)

for x, y in batches:
    loss = loss_fn(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step(loss.item())
```

Use `HopeOptimizer` in place of a normal PyTorch optimizer: each MLP in the continuum memory system only updates
every few steps, on its own interval, and the optimizer keeps track of that.

`build_hope_block` options:

- `cms_intervals=(1, 2, 4, 8, 16)`: steps each MLP waits between updates. Largest first, `(16, 8, 4, 2, 1)`, gives
  the inverted version.
- `adaptive_gating=True`: training searches for better intervals as it goes.
- `cms_hidden_dims=(640,)`, `memory_chunk_size=8`: MLP size and how often Titans updates its memory.



Todo:
Finished:  
- Data downloader/pipeline
- Embed layer
- Classification head
- CMS model
- Implement titans model
- Wrap the HOPE Foundation Model (Titans + CMS) together
- Masking pretraining loss function
- Unit test CMS Module
- Contrastive Loss function for pretraining
- CMS Adaptive Gating
- CMS MLP inversion
- MLP Inversion Unit Tests
- Unit test data downloader
- Unit test embed
- Unit test Classification
- Timescale Modification (Check the ucr data, most are too short for this to be viable)
- Train and test baseline model for initial results
- Statistical vector head testing results
- Adaptive Gating testing results
- CMS Adaptive Gating Unit Tests
- Timeseries Forecasting
