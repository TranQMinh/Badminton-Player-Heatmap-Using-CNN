# Foot CNNs trained with augmented images

**Question:** how much do augmented images help, and do the best models of `basic_cnn/` stay the best?

**Answer:** they cut the error of the same network by almost 40%. Two hidden dense layers are the lowest.

| Model | Original images only (px) | With augmented images (px) |
|---|---|---|
| `03.Conv5`, the plain model | 17.3 | 10.8 |
| `15.ShortcutBack` | 16.8 | 10.8 |
| `17.Dense64` | 16.8 | 12.4 |
| `19.TwoDense` | 15.7 | **9.9** |

Mean val error on the 87 original validation images, in pixels on a 512×288 image. The right column is the mean of 3 seeds. Differences below about 1.0 px can come from the seed alone. The test set is not used.

- **Setup:** 680 original + 6,800 augmented images, 256×144, Adam, learning rate 1e-3, batch 32, 20 epochs, Smooth L1 loss.
- **Next step:** `19.TwoDense` was trained again with other losses in [`losses_aug/`](../losses_aug/README.md). The final `weights/footnet.pt` comes from there. The best run here (seed 3, epoch 16, 9.5 px) was the final model before that.
- **Keep in mind:** one epoch has 11 times more images, so there are also 11 times more training steps. Part of the gain may come from that.

Every run: `results/all_runs.csv`. Notebook written by Claude, trained by Hiếu on Colab.
