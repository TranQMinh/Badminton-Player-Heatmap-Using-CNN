# How the data is made

Prepared for: **Trần Quang Minh – Meloncheo**

The labels in this repo were first made by a model, then checked and corrected by an AI (Claude), and are then reviewed by eye by the team. This document explains every step, every Python file in `tools/`, and how to make new data. Who did what, and when, is recorded in [data/data_log.csv](../data/data_log.csv).

## 1. The path of the data

```text
Court  Roboflow images -> convert_court.py -> court_points.csv -> check_court_lines.py -> by eye: review_court.html
Feet   images + court points -> autolabel.py -> labels.csv -> crosscheck_feet.py -> by eye: review_feet.html
New    video -> cut_clips.py -> label the court: label.html -> add_images.py -> continue as in the "Feet" row
Last   merge_labels.py -> check_data.py reports 0 errors -> pull request -> augment.py creates more train images
```

Every image needs two kinds of labels:

- **Court points**: 20 intersections of the court lines. They give the homography (the mapping between pixels in the image and metres on the court).
- **Feet**: 2 points per player, where the soles touch the floor. Only points on the floor convert to metres correctly.

## 2. The Python files

They are all in `tools/`. This is a good reading order. Each file starts with a description; read that first, then the `main()` function.

| | File | Purpose | Reads | Writes | Uses |
|---|---|---|---|---|---|
| 1 | `autolabel.py` | Labels both feet automatically | images, `court_points.csv` | `labels.csv`, review list | **YOLO26x-pose** (`ultralytics`), `opencv-python`, `numpy` |
| 2 | `crosscheck_feet.py` | A second model finds the feet again and shows where the two disagree | images, `labels.csv` | `wip/crosscheck_feet.csv` | **MediaPipe Pose** (`mediapipe`), `opencv-python` |
| 3 | `check_court_lines.py` | Measures how many pixels court points are away from the white lines | images, `court_points.csv` | `wip/check_court_lines.csv` | image processing only, `opencv-python` |
| 4 | `check_data.py` | Catches format errors before a pull request | all CSV files, notebooks, code | prints to the screen | Python only |
| 5 | `merge_labels.py` | Merges labels from several people, stops when two people disagree | shared file, personal copies | shared file | Python only |
| 6 | `label_kit/cut_clips.py` | Downloads videos, cuts rallies, takes 1 image every 15 frames | `cuts.csv` | `frames/` | `yt-dlp`, `ffmpeg` |
| 7 | `add_images.py` | Adds new images to the list | `data/raw/` | `court_images.csv` | `opencv-python` |
| 8 | `convert_court.py` | Converts Roboflow (COCO) labels to CSV. Already run, kept so it can be repeated | Roboflow JSON file | `court_points.csv`, `court_images.csv` | Python only |
| 9 | `augment.py` | Augments the train images once the labels are final | train images and labels | `data/aug/`, two `_aug.csv` files | `opencv-python` |

Three pages open in Chrome without installing anything: `tools/review_feet.html` (view and correct feet), `tools/review_court.html` (view and correct court points), `tools/label_kit/label.html` (label from scratch).

YOLO and MediaPipe are pretrained models. They are used only to make labels. CourtNet, FootNet and `run.py` do not use them.

## 3. How autolabel.py finds the feet

1. **Compute the homography `H`** from the 20 court points: function `load_courts`.
2. **Find people** with YOLO-pose in the part of the image that contains the court, and take the left and right ankle: function `find_people`.
3. **Lower the ankles to the floor.** An ankle is about 9 cm above the sole. `up_vector` computes the camera's vertical direction, and `ground` lowers the point by 9 cm along it.
4. **Pick the two players**: drop people standing off court; `y > 6.70 m` is the near player, `y < 6.70 m` the far one: function `players`.
5. **Search again** on a zoomed crop in halves where nobody was found: function `detect_again`.
6. **Drop doubles images**: function `doubles_images`.
7. **Write down doubts** so a person looks there first: function `choose`. Examples: "model is not sure about the foot position", "feet are behind the near player".

### One foot by hand

Image `other_07` frame 13150, the near player's right foot in the image. YOLO puts the ankle at pixel (909.9, 889.9).

| Method | x (m) | y (m) |
|---|---|---|
| Convert the ankle directly to metres, without lowering | 2.770 | 11.374 |
| Lower by 9 cm, then convert | 2.773 | 11.644 |

Without lowering, the position is 27 cm too close to the net. The point stored in `labels.csv` is the lowered position, converted back to pixels with `H`:

```text
H = [ 112.1096   -30.5350    614.2231 ]
    [  -0.0676     7.0378    484.8803 ]
    [   0.000145  -0.032159    1      ]

a = 112.1096 × 2.773 - 30.5350 × 11.644 + 614.2231 = 569.55
b =  -0.0676 × 2.773 +  7.0378 × 11.644 + 484.8803 = 566.64
c = 0.000145 × 2.773 - 0.032159 × 11.644 + 1       = 0.6259

u = a / c = 909.9        v = b / c = 905.3
```

In `labels.csv` this row is (910, 905.3). The difference of at most 0.1 pixel comes from rounding.

## 4. How the labels were checked

| Step | Method | Result |
|---|---|---|
| Doubts listed by `autolabel.py` | The script reports when it is not sure | 203 players, 84 of whom needed a correction |
| Second model, `crosscheck_feet.py` | MediaPipe finds the feet again; gaps above 10% of the person's height are reported | 232 players, 58 of whom needed a correction |
| AI looks at crops | Claude looked at a crop of all 1,708 players | Points corrected for 118 players, the right player selected again in 1 case |
| `airborne` | Claude looked at zoomed crops of 198 players who might be jumping | 46 players have the value 1, judged from single images |
| Court points, `check_court_lines.py` | Measure the distance to the white lines, then compare the image before and after the correction | 78 images corrected, listed in [data/court_fixes.csv](../data/court_fixes.csv) |

Together the two automatic methods catch 96 of the 118 players that needed a correction. **The other 22 only show up when looking at every image, so the review by eye cannot be skipped.** The same holds for court points: on the original labels, `check_court_lines.py` reports 111 images, which include 64 of the 78 that needed a correction.

Not in the repo:

- The script that aligned images from the same camera angle to correct the 78 court images. It was a one-off draft with some choices made by eye. Its result is in `court_points.csv`.
- The script that made the train, val and test split. Its result is in `splits.csv`.
- `crosscheck_feet.py` and `check_court_lines.py` are cleaned-up versions of the draft scripts used for checking. The numbers in the table were measured with these two versions.

## 5. Review the existing data

This only needs Python and Chrome. The images must be in `data/court_roboflow/` (extracted from `data_court.zip`).

1. Open `tools/review_feet.html` and choose the `data` folder.
2. Go through the whole **Test set** list, then **Review first**. `Space` means correct, a click moves a foot, `H` marks a hidden foot, `B` means both feet are off the floor. Rows you correct get `source = manual` automatically.
3. Note the "reviewed" number of each list, then click **Download labels.csv**. Rename the file to `labels_<your name>.csv` and put it in `data/wip/`.
4. Merge it into the shared file: `python tools/merge_labels.py data/labels.csv data/wip/labels_<your name>.csv`. Add `--delete` if you removed images with `D`.
5. Open `tools/review_court.html` to look at the court points, starting with the images in `data/court_fixes.csv`. After corrections, download the file, rename it and merge it as in steps 3 and 4, with `court_points.csv`.
6. Add a row to `data/data_log.csv`: date, person, task, tool, how many reviewed, how many changed. Use Notepad or VS Code, not Excel, because Excel damages the format.
7. Run `python tools/check_data.py`; it must report 0 errors.

## 6. Make new data from a video

Install once:

```text
pip install -r requirements-label.txt
winget install Gyan.FFmpeg
```

Open a new terminal after installing ffmpeg. The commands below are run from the repo root.

1. **Choose rallies.** Singles only, with a fixed camera behind the court. Write one row per rally in `tools/label_kit/cuts.csv`; the format is in the [README](../tools/label_kit/README.md).
2. **Cut the images.**
   ```text
   cd tools/label_kit
   python cut_clips.py cuts.csv
   cd ../..
   ```
3. **Label the court.** Open `tools/label_kit/label.html`, enter your name, choose the `frames` folder, go to **2. Court** and label one image per clip. Click **Download CSV** and put `court_points_<your name>.csv` in `data/wip/`.
4. **Add the images to the list.** Copy the images from `frames/` to `data/raw/`, run `python tools/add_images.py`, then add a row `<clip>,<split>` to `data/splits.csv`. All clips of one match must be in the same split.
5. **Check and merge the court points.** Label again if the offset is above 1.1 pixels.
   ```text
   python tools/check_court_lines.py --points data/wip/court_points_<your name>.csv
   python tools/merge_labels.py data/court_points.csv data/wip/court_points_<your name>.csv
   ```
6. **Label the feet automatically, cross-check, then merge.** The first run downloads the YOLO and MediaPipe models.
   ```text
   python tools/autolabel.py --new
   python tools/crosscheck_feet.py --labels data/wip/labels_new.csv --add
   python tools/merge_labels.py data/labels.csv data/wip/labels_new.csv
   ```
   On a slow computer add `--model yolo26m-pose.pt` to the first command; it is faster but less accurate. Delete `labels_new.csv` after merging so the next run can start.
7. **Look at every new image**, then continue from step 3 of section 5.
8. **Record the new image set** in `data/versions.csv` and upload the image zip to Drive.

## 7. Known limits

- The test labels are also made by a model. The error on the test set is the distance to these labels, and the report must say so. The more carefully people review them, the more the number can be trusted.
- One raised foot: the point in the image is right, but its position in metres is off, because the foot is not on the floor.
- `check_court_lines.py` does not notice a point that slides along its line.
- About 174 of the 185 videos have a green court. New data should come from other colors first.
