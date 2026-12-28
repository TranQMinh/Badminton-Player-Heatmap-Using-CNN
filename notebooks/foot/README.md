# Foot notebooks (FootNet)

Input: an image. Output: both feet of the near and the far player, so 2 players × 2 feet × (u, v) = 8 numbers. Labels: `data/labels.csv`, explained in [data/README.md](../../data/README.md).

**Final model:** two hidden dense layers, L1 loss, augmented images, seed 1, saved as `weights/footnet.pt`. In the program it is off by 9.0 px: 0.32 m for the near player, 0.70 m for the far player.

## Results

Mean error per foot on the 87 validation images, in pixels on a 512×288 image. Lower is better. The test set is not used.

| Step | Notebook | Training images | Val error (px) |
|---|---|---|---|
| 0 | To beat: always predict the average position | | 36.3 |
| 1 | `minh_01_baseline_cnn` | 680 original | 21.7 |
| 2 | [`basic_cnn/`](basic_cnn/00.Summary.ipynb), 21 notebooks | 680 original | 15.7 to 23.4 |
| 3 | [`basic_cnn_aug/`](basic_cnn_aug/README.md), 4 models | + 6,800 augmented | 9.9 to 12.4 |
| 4 | [`losses_aug/`](losses_aug/README.md), 3 losses | + 6,800 augmented | **9.5** to 10.1 |

1. **First CNN.** The same network as the first court CNN: 512×288 images, BatchNorm, learning rate 1e-4, 20 epochs. Mean of 3 runs (21.7, 21.2, 22.4). The train error is 10.5 px: overfitting.
2. **One change per notebook,** the same series as for the court. 256×144 images, mean of 3 to 5 runs. The plain model with 5 conv layers gives 17.3. Two hidden dense layers are the lowest with 15.7, just above the run-to-run noise. Only 2 conv layers are clearly worse (23.2).
3. **Augmented images.** The same 5-layer model falls from 17.3 to 10.8, the largest gain of all steps. Two dense layers are again the lowest with 9.9.
4. **Another loss for the two-dense model.** L1 9.5, Wing 9.8, Smooth L1 10.1. The gain is within the run-to-run noise.

Notebooks written by Claude. Steps 1, 2 and 4 were also run by Claude, step 3 by Hiếu on Colab.

## Hidden feet

Foot 1 is the left foot **in the image**. When only one foot of a player is visible (39 rows), it is always stored as foot 1, whichever side it is on. In 8 more rows no foot is visible. All these rows are left out of the loss and the error. With them, always predicting the average position would give 36.7 px instead of 36.3.

## New notebook

Copy `notebooks/template_notebook.ipynb` here and name it `<name>_<number>_<task>.ipynb`, for example `minh_02_unet.ipynb`. Everyone counts their own numbers. Add failed attempts to the table too.
