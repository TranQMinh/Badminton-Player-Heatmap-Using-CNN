# Badminton Heatmap

Turns a badminton singles video into a court heatmap for each player. The program finds the court and the players' feet on its own, converts pixels to metres, and updates the heatmap next to the video. Both models are trained from scratch, with no pretrained weights.

<!-- DEMO: once there are results, add docs/demo.gif and replace this line with ![Demo](docs/demo.gif). Use a video filmed by the team, not TV footage. -->

> **Status: in progress.** The data, the labeling tools and the program (`run.py`, `src/`) are written. The final court and foot models are still to be chosen.

## How it works

```text
video -> CourtNet: 20 court line intersections -> fitted to the white lines -> homography (pixels to metres)
      -> FootNet: both feet of each player -> midpoint in metres -> position on court
      -> smoothing -> heatmap of time spent in each area
```

- **Feet, not the body centre.** A homography is only valid for points on the floor. The body centre is above it, so its position would be wrong.
- **20 court points, not 4 corners.** Near corners are often out of frame. Any 4 visible points, no 3 of them on one line, are enough.
- **Time, not frame count.** The heatmap adds up seconds, so a slow machine that skips frames still gives the right picture.

## Results

Mean error on the validation set, in pixels on a 512×288 image. The first row is the error when always predicting the average position, so a model has to beat it.

| Model | Court | Feet |
|---|---|---|
| Always predict the average position | 17.4 | 36.7 |
| Baseline CNN | 7.6 | not trained yet |

Every experiment is logged in [notebooks/court](notebooks/court/README.md) and [notebooks/foot](notebooks/foot/README.md).

## Data

- 1,500 images from 185 videos, 20 labeled court points each. Split by video: 1,197 train, 151 validation, 152 test.
- Foot labels (one point per foot) for 854 singles images in all three splits, produced by a pose model and corrected by an AI assistant, with a check by eye by the team still to come. Test labels are made the same way, so the test error measures distance to these labels. The pose model is used only for labeling, never in training or in the final program.
- Images are not stored in this repo. Download steps and file formats: [data/README.md](data/README.md).

## Repository

```text
notebooks/   experiments: court/ and foot/, each with a results table
data/        labels as CSV
tools/       labeling, merging and checking data
src/         final code used by run.py
weights/     the two final models
docs/        decision log
tests/       tests for tools/ and src/
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                    # opens the window; needs the two trained models in weights/, not uploaded yet
```

What each file of the program does: [docs/program.md](docs/program.md).

## Team

| Member | Role |
|---|---|
| [Trần Quang Minh](https://github.com/TranQMinh) | Models |
| Hiếu | Models |
| Yến | Data |
| Như | Data |

<!-- Each member fills in their own full name, GitHub link and contribution. Only add someone with their consent. -->

The scripts in `tools/`, the notebook template and part of the documentation were written with help from Claude (Anthropic).

How we work together: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

- Code: MIT, see [LICENSE](LICENSE).
- Court images and labels: [CourtBadmintion](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk) v8 by HighlightSportBT on Roboflow, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed the format and corrected some labels, see [data/README.md](data/README.md).
