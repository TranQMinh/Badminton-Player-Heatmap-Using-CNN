# Badminton Heatmap

Give it a video of a badminton singles match. It draws a heatmap of where the players spend their time on court, live, next to the video.

**[Watch the 2-minute demo](demo.mp4)**, or run it on your own video:



https://github.com/user-attachments/assets/ba3cc099-b081-4db3-8714-d074d476e2b5



## Run it

You need Python 3.10 or newer. The trained models are already in this repo, and the program finds the court by itself. No GPU is needed.

```bash
git clone https://github.com/TranQMinh/Badminton-Player-Heatmap-Using-CNN.git
cd Badminton-Player-Heatmap-Using-CNN
pip install -r requirements.txt
python run.py path/to/video.mp4
```

Or start it with `python run.py` and choose a video in the window with **Browse file...**

<details>
<summary><b>On Ubuntu</b>: install tkinter and use a virtual environment first</summary>

```bash
sudo apt install python3-tk python3-venv
python3 -m venv .venv
source .venv/bin/activate
# optional, skips several GB of GPU files:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run.py path/to/video.mp4
```

</details>

**Which video works:** singles, 16:9, one fixed camera behind the court, the whole court in the frame, no cuts.

**What you see:** the video on the left, the heatmap on the right (blue = little time, brown = a lot). It shows the player on the near side. The list above the heatmap switches between **Our side**, **Opponent** and **Both**.

**Where the result is saved:** when the video ends, the three heatmaps are written to `runs/heatmaps/`.

| Button | What it does |
|---|---|
| Browse file... | Choose a video. Videos placed in the folder `videos/` also appear in the list above the video |
| Bar below the video | Pause (two lines) and go on (triangle). A pause adds no time to the heatmap |
| Replay | Play the last run again without the models |
| Run again | Detect everything again on the same video |
| Record | Save the window as a video in `runs/recordings/`, until it is pressed again |
| Quit | Close the program |

| Problem | Fix |
|---|---|
| `No module named 'tkinter'` | Ubuntu: `sudo apt install python3-tk`. Windows and macOS: use Python from [python.org](https://www.python.org/downloads/) |
| `externally-managed-environment` when installing | Use the virtual environment in the Ubuntu steps above |
| The heatmap stays empty | The court was not found. Check that the video fits the description above |

More about the window and the code: [docs/program.md](docs/program.md).

## How it works

```text
frame -> CourtNet -> 20 court points -> fit to the white lines -> homography (pixels to metres)
      -> FootNet  -> 4 feet -> metres -> midpoint of each player -> smoothing
      -> add the seconds to the heatmap
```

Two plain CNNs do the detection. Both are trained from scratch, with no pretrained weights.

| | CourtNet | FootNet |
|---|---|---|
| Finds | 20 line intersections (40 numbers) | 2 feet of 2 players (8 numbers) |
| Network | 5 conv layers, 1 hidden dense layer | 5 conv layers, 2 hidden dense layers |
| Training | Progressive (starts with 2 conv layers, adds one every 4 epochs), Smooth L1 loss | L1 loss |
| Parameters | 774,600 | 1,327,784 |

Input: an RGB image of 256×144.

Why it is built this way:

- **Feet, not the body centre.** A homography is only valid for points on the floor. The body centre is above it, so it would land too far from the camera.
- **20 points, not 4 corners.** Any 4 points give the homography, as long as no 3 of them are on one line. The other points make up for errors.
- **Fitting to the white lines.** CourtNet only has to be roughly right. Image processing then moves the court onto the lines, and refuses it when the lines do not match.
- **Seconds, not frames.** A slow computer skips frames, but the time adds up to the same heatmap.

## Results

All numbers are measured on the **validation set**. The test set has not been used yet.

| Final models, inside the program | Error |
|---|---|
| Court, CourtNet alone | 3.1 px, 0.18 m |
| Court, after fitting to the white lines | **0.03 m** (worst image: 0.07 m) |
| Feet | 9.0 px |
| Position of the near player | **0.32 m** |
| Position of the far player | **0.70 m** |
| Speed, 1080p video on a 4-core CPU | about 56 FPS, without the time to show the window on screen |

How we got there. Mean error in pixels on a 512×288 image, lower is better:

| Step | Court | Feet |
|---|---|---|
| Always predict the average position (a model must beat this) | 17.4 | 36.3 |
| First CNN, 512×288 images | 7.6 | 21.7 |
| CNN with 5 conv layers, 256×144 images | 8.1 | 17.3 |
| Same CNN + augmented images | 4.4 | 10.8 |
| Best variant + augmented images | 3.6 | 9.9 |
| FootNet with L1 loss | | 9.5 |
| Final models: the best single run, inside the program | **3.1** | **9.0** |

The rows from the 5-layer CNN to the L1 loss are means of 3 to 5 runs. The last row is one chosen run, so it looks slightly better than an average run would. The gain from the L1 loss is within the run-to-run noise.

**What we learned:** more varied images helped far more than a different network. In 21 notebooks per model we changed one thing at a time, and few changes were clearly larger than the noise. Adding augmented images to the same CNN cut the error by about 45% for the court and almost 40% for the feet.

Every experiment, including the failed ones: [notebooks/court](notebooks/court/README.md) and [notebooks/foot](notebooks/foot/README.md).

## Known limits

- **The far player is less accurate.** One pixel covers more metres on the far side. 20 of 80 far players in the validation set land in the wrong third of their half.
- **Jumps.** With both feet in the air, the position is too far from the camera: about 2 m for a jump of 0.5 m.
- **Low camera angles and cuts.** The court may not be found at a low angle. After a cut, wrong positions can be added for up to 2 seconds.
- **Few court colors.** 174 of the 185 training, validation and test videos have a green court.
- **Foot labels come from a model.** The foot error is the distance to those labels, see below.

## Data

- **Court:** 1,500 images from 185 videos with 20 points each, from [Roboflow](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk). We corrected the points of 78 images.
- **Feet:** 854 singles images, 1,708 players. A pose model labeled the feet, Claude checked every player and corrected 119, then Như reviewed 264 images by eye, including the whole test set. The pose model is used only for labeling, never in training or in the program.
- **Augmented images:** 11,970, made from the training images only.
- **Split by video:** 1,197 training, 151 validation and 152 test images. Videos with the same court and camera angle stay in the same split.

The labels are in this repo, the images are not. Download steps and file formats: [data/README.md](data/README.md).

## Repository

```text
demo.mp4     the program running, about 2 minutes
run.py       starts the program
src/         the code used by run.py
weights/     the two final models
notebooks/   experiments: eda/, court/ and foot/
data/        labels as CSV
tools/       making, checking and augmenting data; evaluate.py measures the models
tests/       tests for src/ and tools/
docs/        how the program works, how the data was made, decision log
```

```bash
python -m unittest discover tests     # run the tests
python tools/evaluate.py              # measure the models again; needs the images, see data/README.md
```

## Team

| Member | Led | Also worked on |
|---|---|---|
| [Trần Quang Minh](https://github.com/TranQMinh) | Baseline models for court and feet, overall direction | Court dataset, design decisions, repository, the two series of 21 CNN notebooks |
| [Mai Việt Hiếu](https://github.com/MaiVHieu26) | Models after the baseline, evaluation, the program | First court trial, training with augmented images, heatmap, window |
| [Nguyễn Thị Tố Như](https://github.com/nguyenthitonhu100207st-dev) | Data and foot labels | Review of court and foot labels, EDA notebook |
| [Nguyễn Ngọc Xuân Yến](https://github.com/XYeen93302) | Image augmentation | The 11,970 augmented images |

**Use of AI:** we used Claude (Anthropic) in almost every step. It wrote most of the code, notebooks and documentation. Our rule is that the person in charge of a part reads and checks it before pushing it with their own account.

How we work together: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

- Code: MIT, see [LICENSE](LICENSE).
- Court images and labels: [CourtBadmintion](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk) v8 by HighlightSportBT on Roboflow, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our changes are listed in [data/README.md](data/README.md#source).
