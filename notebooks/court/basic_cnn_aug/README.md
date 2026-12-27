# Court CNNs trained with augmented images

4 models from `basic_cnn/`, trained on 1,197 original + 11,970 augmented images. Notebook written by Claude, trained by Hiếu on Colab. Val error in pixels on a 512×288 image, on the 151 original val images, mean of 3 runs. The first baseline had 7.6.

| Model | Original images only | With augmented images |
|---|---|---|
| `03.Conv5` | 8.1 | 4.4 |
| `14.GradientNorm` | 7.7 | 4.4 |
| `16.ProgressiveTraining` | 7.5 | **3.6** |
| `21.Dropout` | 7.7 | 5.7 |

`weights/courtnet.pt` is `16.ProgressiveTraining`, seed 1, epoch 16: 3.3 px. Differences below about 0.4 px can come from the seed alone. Every run: `results/all_runs.csv`.
