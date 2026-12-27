# Trained models

Only the two final files belong here: `courtnet.pt` and `footnet.pt`. Trial versions stay on Drive, in the `runs/` folder.

Every time a `.pt` file is committed again, git keeps both the old and the new version, so commit only after the final choice.

| File | From notebook | Val error (px) | Data version | Date |
|---|---|---|---|---|
| `courtnet.pt` | | | | |
| `footnet.pt` | | | | |

A checkpoint is a dictionary with `model`, `size`, `y_mean`, `y_std` and, for other layer sizes, `config`. The format is described in [docs/program.md](../docs/program.md). Load it with `torch.load(..., map_location="cpu", weights_only=True)`, so the file also opens on a computer without a GPU.
