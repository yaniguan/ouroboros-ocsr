# Stereo head CPU smoke test (`scripts/stereo_smoke.py`)

A small check that the 2D stereo head learns once its targets reach the loss (#142). It is not
an accuracy result: the model is tiny (0.29M parameters), the images are 192 px, and it trains for
400 steps on CPU.

```
python scripts/stereo_smoke.py --source zinc250k --cache data_cache --steps 400 --out runs/stereo_smoke_zinc
```

Data: 1,200 train and 128 val ZINC250k molecules (70% with stereo), rendered with the shard
builder and the v2 recipe (R-groups p=0.5, real-style degradation). Both runs use the same seed,
data and model. `before` drops `stereo_targets` from the loss call, as the Trainer did before the
fix; `after` is the current Trainer. The held-out numbers use the 128 fixed val rows.

| | before | after |
|---|---:|---:|
| held-out stereo loss, step 0 → 400 | 0.715 → 0.672 | 0.715 → 0.494 |
| held-out stereo peak hit rate at step 400 | 0.0% | 36.8% |
| train stereo loss, first → last log window | not computed | 0.650 → 0.438 |
| train token loss, first → last log window | 3.314 → 1.614 | 3.313 → 1.618 |
| largest change in any stereo head weight | 0.0 | 0.104 |

`before` still moves a little because the shared encoder changes under the frozen head.
Peak hit rate = share of target peak cells (target >= 0.5) where the head predicts >= 0.5.

Target layout check: on 280 stereo rows, 27 (9.6%) got different heatmaps when targets were drawn
from the label SMILES (a fresh 2D layout) instead of the drawn MolBlock. New shards now store the
MolBlock, so targets match the picture.

Files: `summary.json`, `curves.csv` (every 20 steps), `curves.png`.
