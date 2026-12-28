# Trained models

Only the two final files belong here: `courtnet.pt` and `footnet.pt`. Trial versions stay on Drive, in the `runs/` folder.

Every time a `.pt` file is committed again, git keeps both the old and the new version, so commit only after the final choice.

| File | From notebook | Val error (px) | Data version | Date |
|---|---|---|---|---|
| `courtnet.pt` | `notebooks/court/basic_cnn_aug/` (`16.ProgressiveTraining`, seed 1) | 3.3 | original_v1 + aug_v1 | 2026-12-27 |
| `footnet.pt` | `notebooks/foot/losses_aug/` (`19.TwoDense` with L1 loss, seed 1) | 9.0 | original_v1 + aug_v1 | 2026-12-28 |

A checkpoint is a dictionary with `model`, `size`, `y_mean`, `y_std` and, for other layer sizes, `config`. The two files here also name their `architecture`; the parts that only help training were removed from them. The format is described in [docs/program.md](../docs/program.md). Load it with `torch.load(..., map_location="cpu", weights_only=True)`, so the file also opens on a computer without a GPU.
