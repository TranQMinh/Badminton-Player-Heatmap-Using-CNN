# The program

Prepared for: **Trần Quang Minh – Meloncheo**

`python run.py` opens the window, `python run.py video.mp4` plays a video at once. It needs Python 3.10 or newer, the packages in `requirements.txt`, and tkinter (part of Python on Windows and macOS; on Ubuntu: `sudo apt install python3-tk`).

## From one frame to the heatmap

```text
frame -> CourtNet -> 20 points -> fit to the white lines -> homography (pixels to metres)
      -> FootNet  -> 4 feet    -> metres -> midpoint of each player -> smoothing -> add seconds to the heatmap
```

| File | Job |
|---|---|
| `run.py` | Loads the two models and opens the window |
| `src/model.py` | The CNN class and `load_model()` |
| `src/court.py` | Finds the court: CourtNet, then fitting to the white lines |
| `src/footnet.py` | Finds the feet and turns them into a position in metres |
| `src/tracking.py` | Smooths the position of one player, drops impossible jumps |
| `src/heatmap.py` | Adds up seconds per 10 cm cell and draws the heatmap |
| `src/pipeline.py` | Connects the parts above and plays the video in a background thread |
| `src/window.py` | The window: shows results, calculates nothing |
| `src/dataset.py`, `src/metrics.py` | Reading labels and measuring errors |
| `tools/evaluate.py` | Measures the trained models on the validation images |

## Why CourtNet is followed by fitting

The baseline CourtNet puts the court about 0.6 m away from the right place, which is too much for a heatmap. But the guess is close enough to know where each line should be. So the program moves the guessed court until its lines lie on the white lines of the image. No other model is used, only image processing.

Measured on the 151 validation images with the baseline CNN. The settings of the fitting were chosen on the same images; the test split has not been used.

| | Mean error | Worst image |
|---|---|---|
| CourtNet alone | 0.59 m | 3.02 m |
| After fitting | 0.03 m | 0.07 m |

A harder check: all 1,197 training images, with real CourtNet errors from the validation set added to the labels. The court was found in 1,196 of them, with a worst error of 0.09 m, and no wrong court was accepted. The remaining image was refused. With only the errors of the worst validation video (about 3 m), the court was found in 149 of 150 images. The fitting was improved on these same images, so this is not an independent test.

The fitting also gives a score, the share of court lines that lie on a white line. On the validation images, right courts scored 0.93 or more and wrong ones 0.89 or less, so a court is accepted from 0.90. The program checks the score again every half second. When it drops (scene change, camera moved), nothing is added to the heatmap until the court is found again.

## When there is a new trained model

1. The training notebook saves a dictionary with these keys:

   | Key | Content |
   |---|---|
   | `model` | `state_dict()` of the network |
   | `size` | `(height, width)` of the input image |
   | `y_mean`, `y_std` | Mean and standard deviation of the training targets, used to turn the output back into coordinates from 0 to 1 |
   | `config` | `{"channels": [16, 32, 64, 128, 128], "hidden": 128}`; may be left out for the baseline |

   Input: RGB from 0 to 1. Court output: 40 numbers in the order of `POINTS` in `src/court.py`. Foot output: 8 numbers, `[near, far] x [left foot, right foot in the image] x (u, v)`.
2. Another architecture (skip connections, U-Net, other normalization) needs its class in `src/model.py`.
3. Measure it: `python tools/evaluate.py --court runs/<name>/best.pt` or `--feet runs/<name>/best.pt`.
4. If it is better, copy it to `weights/courtnet.pt` or `weights/footnet.pt`. Nothing else changes.

## Known limits

- **Jumps.** While both feet are in the air, the player is placed too far from the camera. FootNet does not predict jumps, so only very large moves are dropped.
- **The whole court must be in the frame**, as in the training images. Other camera angles have not been tested.
- **Slow computer.** Frames are skipped so that the video keeps its speed. The heatmap adds seconds, so it stays right, with fewer samples.
