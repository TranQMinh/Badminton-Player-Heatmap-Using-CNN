# Data

Labels and lists for both models. The images themselves are not in this repo, see [Get the images](#get-the-images).

| | Court (CourtNet) | Feet (FootNet) |
|---|---|---|
| Label file | `court_points.csv` | `labels.csv` |
| Images | 1,500 from 185 videos | 854 singles images from the same set |
| Labels | 20 points per image | 2 feet per player, 1,708 players |
| Train / val / test | 1,197 / 151 / 152 | 680 / 87 / 87 |
| Augmented train images | 11,970 | 6,800 of these also have foot labels |

The test split has not been used yet. It is for one final measurement.

## How this data was made

| Data | First version | Checked and corrected |
|---|---|---|
| Court points | Roboflow set, converted to CSV by `tools/convert_court.py` | Claude (AI) compared all images with the white lines and corrected 78 of them (44 train, 26 val, 8 test) |
| Feet | YOLO26x-pose finds the ankles, `tools/autolabel.py` lowers them to the floor | MediaPipe as a second opinion, then Claude looked at a crop of every player and corrected 119. Như reviewed 264 images by eye: all 87 test images and every image on the review list. 8 players were corrected |
| Augmented images | `tools/augment.py`, 10 operations on every train image | Format check with 0 errors, and Claude looked at 40 samples |

The pretrained pose models are used only here, to make labels. CourtNet, FootNet and `run.py` do not use them.

Who did what and when: [data_log.csv](data_log.csv). Step-by-step instructions and every Python file explained: [docs/data_workflow.md](../docs/data_workflow.md). Responsible: Như (foot labels, court points) and Yến (augmentation).

## Get the images

Only needed for training, `tools/evaluate.py` and the labeling tools. `run.py` does not need them.

1. Download [CourtBadmintion](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk), version v8, COCO format.
2. Extract it to `data/court_roboflow/CourtBadmintion.v8i.coco/`.
3. For the augmented images, run `python tools/augment.py`. It writes about 2.7 GB to `data/aug/`.

The team has the same files as zips on a private Drive folder. Extract them in the repo root with `unzip -n data_court.zip`: the `-n` keeps the newer CSV files of the repo.

These folders are ignored by git:

| Folder | Content | File on Drive |
|---|---|---|
| `court_roboflow/` | 1,500 original images | `data_court.zip` |
| `aug/` | Augmented images, made from train images only | `aug_v1.zip` |
| `raw/` | New images taken from videos (none in this version) | |
| `wip/` | Personal label copies before merging, and the results of the checking scripts | |

## Conventions

`u`, `v` are pixels in the original image, measured from the top left corner. Points that are not visible have `visible = 0` and empty `u` and `v`.

## Files in the repo

| File | Columns | Content |
|---|---|---|
| `splits.csv` | video, split | Which split a video belongs to: 150 train, 18 val, 17 test |
| `court_images.csv` | video, frame, image, width, height, note | Path (relative to `data/`) and size of every image |
| `court_points.csv` | video, frame, point, u, v, visible | 1,500 images × 20 court points |
| `labels.csv` | video, frame, side, u1, v1, visible1, u2, v2, visible2, airborne, source | Both feet of every player: 854 singles images (680 train, 87 val, 87 test), 2 rows per image. See below |
| `labels_to_review.csv` | video, frame, side, reason | Images worth looking at first, with the reason |
| `data_log.csv` | date, person, task, tool, reviewed, changed, note | One row for every time data was made or reviewed |
| `court_fixes.csv` | video, frame, split, mean_shift, max_shift, line_offset_before, line_offset_after | 78 images with corrected court points: how many pixels they moved, and their distance to the white lines before and after |
| `versions.csv` | version, date, person, drive_file, images, note | One row for every change of the image set |

Made by `tools/augment.py`, train images only:

| File | Columns |
|---|---|
| `court_points_aug.csv` | image, video, frame, point, u, v, visible |
| `labels_aug.csv` | image, video, frame, side, u1, v1, visible1, u2, v2, visible2, airborne, source |

Augmented images are named `<video>_<frame>_<op>.jpg`. The operations are `blur`, `sharpen`, `lighter`, `darker`, `color` (slight color shift of the whole image), `court_color` (new floor color, the lines stay white), `flip` (left to right), `crop125` and `crop165` (zoomed in 1.25 and 1.65 times) and `occlusion` (a few court points are hidden).

## Foot labels: `labels.csv`

One row per player, 2 rows per image (`near`, then `far`). Example (made-up numbers):

```csv
video,frame,side,u1,v1,visible1,u2,v2,visible2,airborne,source
match_13,8466,near,900,860,1,1000,850,1,0,manual
match_13,8466,far,610,402,1,,,0,0,auto
match_20,150,near,720,790,1,805,770,1,1,manual
```

| Column | Meaning |
|---|---|
| `side` | `near` is the player in the half close to the camera, `far` the one in the other half |
| `u1`, `v1` | The foot on the left **in the image** (smaller u), where the sole touches the floor |
| `u2`, `v2` | The foot on the right in the image. These are not the person's own left and right foot |
| `visible1`, `visible2` | 1 when visible, 0 when hidden, with empty coordinates |
| `airborne` | 1 when both feet are off the floor. The points still mark where the feet are in the image |
| `source` | `manual` when a person labeled or corrected the row, `auto` when a model made it |

- If only one foot is visible, it goes in `u1`, `v1`, whichever side it is on. Such a row has no midpoint.
- The midpoint is not stored. The code computes it when needed: convert each foot to metres, then average. For the first example row, in the image: ((900 + 1000) / 2, (860 + 850) / 2) = (950, 855).
- When an image is flipped, the new `u` = W - u, then foot 1 and foot 2 are swapped so that foot 1 stays on the left.
- Old-format files (8 columns, one midpoint per player) cannot be split into two feet automatically. Open `tools/review_feet.html` and click "Load old-format file": the page keeps what is still usable and shows the old points as a guide for labeling again.

## Court point names

`x1` to `x5` go from left to right, `y1` to `y6` from far to near the camera. For example, `x1y6` is the near left corner.

| Name | x1 | x2 | x3 | x4 | x5 |
|---|---|---|---|---|---|
| metres | 0 | 0.46 | 3.05 | 5.64 | 6.10 |

| Name | y1 | y2 | y3 | y4 | y5 | y6 |
|---|---|---|---|---|---|---|
| metres | 0 | 0.76 | 4.72 | 8.68 | 12.64 | 13.40 |

The net is at y = 6.70 m.

## How the split was made

- By video, never by image: images of one video are almost the same.
- Videos with the same court and camera angle (89 groups) stay in the same split, so test views do not leak into training.
- Out of 3,000 random splits we took the one that best balances the number of images and the share of singles images (about 57% in each split).
- All 3 videos with a red court are in the test split, to measure how the models handle a color they have not seen.

## Known limits

- The foot labels are machine labels that were reviewed in part. 590 train and val images have not been reviewed by a person, so a foot error is the distance to these labels.
- `source = manual` marks the 8 rows a person corrected. An `auto` row in the test split was reviewed and left as it was.
- 47 of 1,708 players have at least one hidden foot. These rows are left out of the loss and the error.
- `airborne` (46 players) was judged by Claude from single images, so it is not used for training.
- 174 of the 185 videos have a green court, 7 blue, 3 red and 1 gray.
- 644 doubles images and 2 images from breaks in play (`match_176` frames 3822 and 36719) have no foot labels.

## Source

Court images and labels: "CourtBadmintion" by [HighlightSportBT](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk), Roboflow Universe, license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes from the original:

- Converted from COCO to CSV.
- Removed the 2 net post points, which were off by about 4 px. 22 points became 20.
- Removed 8 duplicate label copies and merged `match_79` into `match_44`, because they are the same match.
- Replaced the court points of 78 misaligned images with points matched from images of the same camera angle and aligned to the white lines. They moved by 3.3 px on average in the original image. List: `court_fixes.csv`.
- Swapped the left and right names in `other_01` frame 22035.
- Added the foot labels, which are not part of the Roboflow set.
