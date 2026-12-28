# Foot notebooks (FootNet)

Input: an image. Output: both feet of the near and the far player, so 2 players × 2 feet × (u, v) = 8 numbers. Labels: `data/labels.csv`; the columns are explained in [data/README.md](../../data/README.md).

Foot 1 is the left foot in the image. When only one foot of a player is visible (39 rows at the moment), it is always stored as foot 1, whichever side it is on. In 8 more rows no foot is visible. The simplest choice is to leave these rows out of the loss.

To start a new notebook, copy `notebooks/template_notebook.ipynb` here and name it `<name>_<number>_<task>.ipynb`, for example `minh_01_baseline_cnn.ipynb`. Everyone counts their own numbers.

## Results

Mean error on the val set, in pixels on a 512×288 image. The error is measured per foot, not at the midpoint. Failed attempts are listed too, because the report needs them.

| Notebook | Author | Data | Val error (px) | Notes |
|---|---|---|---|---|
| To beat: always predict the mean position | | original_v1 | 36.7 | near 39.8, far 33.4. A model must be below this |
| `minh_01_baseline_cnn` | Written and run by Claude | original_v1 | 21.7 | Same CNN as the court baseline: 512×288 images, BatchNorm, learning rate 1e-4, 20 epochs. Mean of 3 runs (21.7, 21.2, 22.4). Players with a hidden foot are left out. Near 22.6, far 20.8. Train error 10.5: overfitting |
| `basic_cnn/` (21 notebooks) | Written and run by Claude | original_v1 | 15.7 to 23.4 | Same series as `notebooks/court/basic_cnn/`: one change per notebook, 256×144 images, no augmentation, mean of 3 to 5 runs. Players with a hidden foot are left out (the mean position then gives 36.3). Plain 5-conv model: 17.3 (last epoch: near about 19, far about 17). Lowest: two dense layers, 15.7, just above the run-to-run noise. See `basic_cnn/00.Summary.ipynb` |
| `basic_cnn_aug/` (4 models) | Written by Claude, run by Hiếu | original_v1 + aug_v1 | 9.9 to 12.4 | The best models of `basic_cnn/` trained with 6,800 augmented images, mean of 3 runs. Lowest: two dense layers, 9.9 (15.7 without augmented images) |
| `losses_aug/` (3 losses) | Written and run by Claude | original_v1 + aug_v1 | 9.5 to 10.1 | Two dense layers with another loss, mean of 3 runs: L1 9.5, Wing 9.8, Smooth L1 10.1. The gain is within the run-to-run noise. `weights/footnet.pt` is the best L1 run, 9.0 |
