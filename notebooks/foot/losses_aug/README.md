# Foot CNN: comparing 3 loss functions

**Question:** the foot error is only about 10 px, where Smooth L1 pulls more and more weakly. Does a loss that keeps pulling do better?

**Answer:** L1 has the lowest pixel error, but the gain is not proven. The final `weights/footnet.pt` uses L1.

| Loss | Best epoch (px) | Last 5 epochs (px) | Near player | Far player |
|---|---|---|---|---|
| Smooth L1 (used before) | 10.07 | 11.02 | 0.35 m | 0.76 m |
| **L1** | **9.46** | **10.14** | 0.34 m | 0.73 m |
| Wing (w = 10 px, e = 2 px) | 9.83 | 10.40 | 0.36 m | 0.69 m |

Mean of 3 seeds on the 87 original validation images, in pixels on a 512×288 image. Metres are measured with `tools/evaluate.py`. The test set is not used.

- **Setup:** the network `19.TwoDense` from [`basic_cnn_aug/`](../basic_cnn_aug/README.md) with the same 680 original + 6,800 augmented images and 20 epochs. Only the loss changes.
- **Not proven:** L1 is 0.6 px better than Smooth L1, but a difference below about 0.9 px can come from the seed alone. In metres the three are nearly equal.
- **Final model:** L1, seed 1, epoch 15, 8.96 px. It is off by 0.32 m for the near player and 0.70 m for the far player. The model before it (Smooth L1, trained on Colab) had 9.49 px, 0.34 m and 0.66 m.
- **Why Smooth L1 is trained again:** so that all 3 losses ran on the same machine. On Colab it gave 9.87 px.
- **Why only the feet:** after fitting to the white lines the court is off by 0.03 m, so a better CourtNet would hardly change the heatmap.

Every run: `results/all_runs.csv`, plus one CSV per run with all epochs. Notebook written and run by Claude on a CPU. Wing loss: [Feng et al., 2018](https://arxiv.org/abs/1711.06753).
