# Foot CNNs trained with augmented images

4 models from `basic_cnn/`, trained on 680 original + 6,800 augmented images. Notebook written by Claude, trained by Hiếu on Colab. Val error in pixels on a 512×288 image, on the 87 original val images, mean of 3 runs. The trial FootNet had 11.4.

| Model | Original images only | With augmented images |
|---|---|---|
| `03.Conv5` | 17.3 | 10.8 |
| `15.ShortcutBack` | 16.8 | 10.8 |
| `17.Dense64` | 16.8 | 12.4 |
| `19.TwoDense` | 15.7 | **9.9** |

The best run is `19.TwoDense`, seed 3, epoch 16: 9.5 px. It was `weights/footnet.pt` until the L1 model of `losses_aug/` replaced it. Differences below about 1.0 px can come from the seed alone. Every run: `results/all_runs.csv`.
