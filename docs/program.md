# The program

Prepared for: **Trần Quang Minh – Meloncheo**

`python run.py` opens the window, `python run.py video.mp4` plays a video at once. It needs Python 3.10 or newer, the packages in `requirements.txt`, and tkinter (part of Python on Windows and macOS; on Ubuntu: `sudo apt install python3-tk`).

## The window

It opens as large as the screen allows. Drag an edge or a corner to resize it: the video, the heatmap and the text grow together.

| Button | What it does |
|---|---|
| Uploaded videos (list above the video) | Choose one of the videos in the folder `videos/`, or a file that was opened with Browse. The list shows the first 12 |
| Browse file... | Choose any video on the computer and run it |
| Bar below the video | Two lines pause the video and the detection, the triangle goes on from the same frame. The pause adds no time to the heatmap. Also works in a replay. Record keeps recording during a pause |
| Replay | Play the video again with the saved results of the last run. The models are not used, and the heatmap grows in the same way. Grey until a run is finished |
| Run again | Forget the results and detect everything again on the same video |
| Record | Save what the window shows as a video in `runs/recordings/`, at 30 frames per second, until the button is pressed again. At most 1920 pixels wide, without sound and without the mouse pointer |
| Quit | Close the program. A recording that is still running is saved first |

Put your videos in `videos/`. The program makes this folder, and git ignores it: match footage must not be on GitHub. The only exception is `demo.mp4` in the root folder.

Recordings are H.264, about 1 to 2 MB for 20 seconds. This needs ffmpeg, which `pip install -r requirements.txt` brings. Without ffmpeg OpenCV writes an older format that is several times larger.

On Ubuntu, Browse uses zenity, the file dialog of the desktop. Without zenity it uses the simpler dialog of tkinter.

After each run, the three heatmaps are saved in `runs/heatmaps/`.

## From one frame to the heatmap

```text
frame -> CourtNet -> 20 points -> fit to the white lines -> homography (pixels to metres)
      -> FootNet  -> 4 feet    -> metres -> midpoint of each player -> smoothing -> add seconds to the heatmap
```

The heatmap shows a spot once it has collected about 0.3 seconds, and the spot stays from then on. The color is relative: brown is the spot with the most time so far, so other spots can get lighter while the video runs.

| File | Job |
|---|---|
| `run.py` | Loads the two models and opens the window |
| `src/model.py` | The CNN class and `load_model()` |
| `src/court.py` | Finds the court: CourtNet, then fitting to the white lines |
| `src/footnet.py` | Finds the feet and turns them into a position in metres |
| `src/tracking.py` | Smooths the position of one player, drops impossible jumps |
| `src/heatmap.py` | Adds up seconds per 10 cm cell and draws the heatmap |
| `src/pipeline.py` | Connects the parts above and plays the video in a background thread. Also repeats a finished run for Replay |
| `src/screen.py` | Draws the whole window as one picture: video, arrow, heatmap, buttons, text |
| `src/window.py` | Opens the window, shows that picture, reacts to the mouse |
| `src/choose.py` | The list of videos in `videos/` and the dialog to choose a file |
| `src/recorder.py` | Saves the picture of the window as a video |
| `src/fonts/` | The font of the window (Inter, SIL Open Font License) |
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

## Why the window draws its own text

The tkinter that comes with Anaconda on Linux cannot draw smooth letters. So `src/screen.py` draws everything into one picture, with a font from `src/fonts/`, and tkinter only shows it. The window looks the same on every computer, and Record can save that same picture.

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
- **Scene change.** The program needs up to a second to notice that the court is gone. Until then, the wrong positions are still added to the heatmap. Use clips without cuts.
