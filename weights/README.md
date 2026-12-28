# Trained models

The two final models. `run.py` loads them automatically, so there is nothing to download or set up. Both are plain CNNs trained from scratch on the original and the augmented training images.

| | `courtnet.pt` | `footnet.pt` |
|---|---|---|
| Finds | 20 court line intersections | Both feet of the near and the far player |
| Network | `16.ProgressiveTraining`: 5 conv layers, 1 hidden dense layer | `19.TwoDense`: 5 conv layers, 2 hidden dense layers |
| Loss | Smooth L1 | L1 |
| Parameters | 774,600 | 1,327,784 |
| Training images | 1,197 original + 11,970 augmented | 680 original + 6,800 augmented |
| Chosen run | Seed 1, epoch 16, 2026-12-27 | Seed 1, epoch 15, 2026-12-28 |
| Val error in the notebook | 3.3 px | 9.0 px |
| Val error in the program | 3.1 px (0.18 m), 0.03 m after fitting to the white lines | 9.0 px, near player 0.32 m, far player 0.70 m |
| Trained in | [notebooks/court/basic_cnn_aug](../notebooks/court/basic_cnn_aug/README.md) | [notebooks/foot/losses_aug](../notebooks/foot/losses_aug/README.md) |

Pixels are measured on a 512×288 image. Each file is the best of 3 seeds on the validation set, so these numbers look slightly better than an average run would. The test set has not been used yet.

`footnet.pt` was trained before Như's review corrected 8 foot labels. 5 of them are training rows and none are validation rows, so the val error does not change.

## File format

A checkpoint is a dictionary with `model`, `size`, `y_mean`, `y_std` and `architecture`. The parts that only help training were removed. Details: [docs/program.md](../docs/program.md#when-there-is-a-new-trained-model).

```python
torch.load("weights/footnet.pt", map_location="cpu", weights_only=True)
```

## Replacing a model

Measure the new file first with `python tools/evaluate.py --court <file>` or `--feet <file>`. Commit it only after the final choice, because git keeps every old version. Trial models stay out of the repo.
