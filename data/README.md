# Data

## How this data was made

| Data | Done by models and AI | Left for the team |
|---|---|---|
| Images and 20 court points | Taken from the Roboflow set and converted to CSV. AI checked them against the white lines and corrected 78 images | Review and correct with `tools/review_court.html` |
| Both feet of every player | Labeled by YOLO26x-pose, cross-checked with MediaPipe, then AI (Claude) looked at crops and corrected 119 players | Review and correct with `tools/review_feet.html`; corrected rows get `source = manual` |
| Augmented images | Created by `tools/augment.py` from the train images | Look at a trial before running all of it |

The last column is work to do. How far it has come, who reviewed how much and changed how much, is in [data_log.csv](data_log.csv).

Responsible for the data: Như (foot labels, court points) and Yến (augmentation). Step-by-step instructions and an explanation of every Python file: [docs/data_workflow.md](../docs/data_workflow.md).

## Conventions

`u`, `v` are pixels in the original image, measured from the top left corner. Points that are not visible have `visible = 0` and empty `u` and `v`.

## In the repo

| File | Columns | Content |
|---|---|---|
| `splits.csv` | video, split | Split by video: 1,197 train images, 151 val, 152 test |
| `court_images.csv` | video, frame, image, width, height, note | Path (relative to `data/`) and size of every image |
| `court_points.csv` | video, frame, point, u, v, visible | 1,500 images × 20 court points |
| `labels.csv` | video, frame, side, u1, v1, visible1, u2, v2, visible2, airborne, source | Both feet of every player: 854 singles images (680 train, 87 val, 87 test), 2 rows per image. See below |
| `labels_to_review.csv` | video, frame, side, reason | Images worth looking at first, with the reason |
| `data_log.csv` | date, person, task, tool, reviewed, changed, note | One row for every time data was made or reviewed |
| `court_fixes.csv` | video, frame, split, mean_shift, max_shift, line_offset_before, line_offset_after | 78 images with corrected court points: how many pixels they moved, and their distance to the white lines before and after |
| `versions.csv` | version, date, person, drive_file, images, note | One row for every change of the image set |

Running `python tools/augment.py` adds:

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

## Only on our computers and on Drive (ignored by git)

| Folder | Content | File on Drive |
|---|---|---|
| `court_roboflow/` | 1,500 original images | `data_court.zip` |
| `raw/` | Images we took from videos, named `<video>_<frame>.jpg` | `raw_v1.zip` |
| `aug/` | Augmented images, made from train images only | `aug_v1.zip` |
| `wip/` | Personal label copies before merging, and the results of `crosscheck_feet.py` and `check_court_lines.py` | not uploaded |

The Drive folder is private to the team. Others can download the original images from [Roboflow](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk) (version v8, COCO format) and extract them to `data/court_roboflow/CourtBadmintion.v8i.coco/`.

Inside every zip file the paths must start with `data/`. Extract in the repo root with `unzip -n data_court.zip`. The `-n` keeps the newer CSV files in the repo instead of overwriting them with the old ones in the zip.

## Still open

- `labels.csv` was made by a model for train, val and test (`source = auto`): YOLO26x-pose found the ankles, then Claude looked at a crop of every player and corrected 119 of them. Claude also judged the `airborne` column from single images; 46 players have the value 1. An `auto` row has not been corrected by a person.
- The test labels are machine labels too, so the error on the test set is the distance to machine labels. The report must say so.
- 644 doubles images and 2 images from breaks in play (`match_176` frames 3822 and 36719) have no foot labels.
- `court_points.csv` does not include the 493 points that the team corrected during a review.
- `splits.csv` is a proposal the team has not confirmed yet.
- About 174 of the 185 videos have a green court. More courts of other colors are needed.

## Court point names

`x1` to `x5` go from left to right, `y1` to `y6` from far to near the camera. For example, `x1y6` is the near left corner.

| Name | x1 | x2 | x3 | x4 | x5 |
|---|---|---|---|---|---|
| metres | 0 | 0.46 | 3.05 | 5.64 | 6.10 |

| Name | y1 | y2 | y3 | y4 | y5 | y6 |
|---|---|---|---|---|---|---|
| metres | 0 | 0.76 | 4.72 | 8.68 | 12.64 | 13.40 |

The net is at y = 6.70 m.

## Source

Court images and labels: "CourtBadmintion" by [HighlightSportBT](https://universe.roboflow.com/highlightsportbt/courtbadmintion-zrxwk), Roboflow Universe, license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes from the original: converted from COCO to CSV; removed 2 net post points; removed 8 duplicate label copies; merged `match_79` into `match_44`; replaced the court points of 78 misaligned images (moved by 3.3 px on average in the original image) with points matched from images of the same camera angle and aligned to the white lines; swapped the left/right names in `other_01` frame 22035. The team added the foot labels with `tools/autolabel.py`.
