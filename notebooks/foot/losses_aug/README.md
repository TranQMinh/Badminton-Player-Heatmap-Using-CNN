# Foot CNN: comparing 3 loss functions

The step after `basic_cnn_aug/`: the same network (`19.TwoDense`), the same 680 original + 6,800 augmented train images, only the loss changes. Notebook written and run by Claude on a CPU, 3 seeds per loss, 20 epochs. Val error on the 87 original val images, in pixels on a 512×288 image. The test set is not used.

| Loss | Best epoch (px) | Last 5 epochs (px) | Near player | Far player |
|---|---|---|---|---|
| Smooth L1 (used so far) | 10.07 | 11.02 | 0.35 m | 0.76 m |
| **L1** | **9.46** | **10.14** | 0.34 m | 0.73 m |
| Wing (w = 10 px, e = 2 px) | 9.83 | 10.40 | 0.36 m | 0.69 m |

L1 is the lowest, but the gain of 0.6 px is not proven: with 3 seeds, a difference below about 0.9 px can come from the seed alone. In metres the losses are nearly equal.

`weights/footnet.pt` is L1, seed 1, epoch 15: 8.96 px, 0.32 m for the near player and 0.70 m for the far player. The Smooth L1 model before it had 9.49 px, 0.34 m and 0.66 m. L1 was chosen because it has the lowest pixel error and is slightly better for the near player, whom the program shows by default. Metres are measured with `tools/evaluate.py`, mean of the 3 seeds.

Smooth L1 gave 9.87 px on Colab in `basic_cnn_aug/` and 10.07 here. It was trained again so that all 3 losses ran on the same machine.

**Why only the feet:** after `src/court.py` fits the court to the white lines, the court error is 0.03 m. The feet are off by 0.32 m (near) and 0.70 m (far), so a better CourtNet would hardly change the heatmap.

Every run: `results/all_runs.csv`, and one CSV per run with all epochs.
