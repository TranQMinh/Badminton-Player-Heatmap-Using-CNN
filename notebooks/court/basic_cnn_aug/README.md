# Court CNNs trained with augmented images

**Question:** how much do augmented images help, and do the best models of `basic_cnn/` stay the best?

**Answer:** they cut the error of the same network by about 45%. Progressive training is the lowest.

| Model | Original images only (px) | With augmented images (px) |
|---|---|---|
| `03.Conv5`, the plain model | 8.1 | 4.4 |
| `14.GradientNorm` | 7.7 | 4.4 |
| `16.ProgressiveTraining` | 7.5 | **3.6** |
| `21.Dropout` | 7.7 | 5.7 |

Mean val error on the 151 original validation images, in pixels on a 512×288 image. The right column is the mean of 3 seeds. Differences below about 0.4 px can come from the seed alone. The test set is not used.

- **Setup:** 1,197 original + 11,970 augmented images, 256×144, Adam, learning rate 1e-3, batch 32, 20 epochs, Smooth L1 loss.
- **Final model:** `16.ProgressiveTraining`, seed 1, epoch 16, 3.3 px. It is `weights/courtnet.pt`.
- **Dropout** is the worst here. It was chosen because it did well on the original images.
- **Keep in mind:** one epoch has 11 times more images, so there are also 11 times more training steps. Part of the gain may come from that.

Every run: `results/all_runs.csv`. Notebook written by Claude, trained by Hiếu on Colab.
