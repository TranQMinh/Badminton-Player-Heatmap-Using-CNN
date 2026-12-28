# Label kit: get images from a video and label them

For adding new matches to the training data. It is not needed to run the program. The data in this repo was made another way, see [data/README.md](../../data/README.md); this kit is for extending it.

**Install:** [ffmpeg](https://ffmpeg.org/download.html), then `pip install -r requirements-label.txt` in the repo root.

**Which videos:** singles rallies, filmed by one fixed camera behind the court. Courts that are not green help most, because 174 of our 185 videos are green.

## Steps

1. Fill in `cuts.csv`, one row per rally. Example: `examples/cuts_example.csv`.

   | Column | What to write |
   |---|---|
   | `match` | Match name, only plain letters and digits, for example `match01` |
   | `link` | Video link, or the path of a file on your computer |
   | `start`, `end` | Start and end of the rally as minutes:seconds, for example `1:05` |
   | `court_color` | Color of the court |
   | `split` | `train`, `val` or `test`. One match belongs to one split only |

2. In this folder, run `python cut_clips.py cuts.csv`. The images are written to `frames/`.
3. Open `label.html` in Chrome and choose the folder `frames`. Label the court and the feet (one point per foot), then click **Download CSV**.
4. Merge the labels into `data/`: section 6 of [docs/data_workflow.md](../../docs/data_workflow.md#6-make-new-data-from-a-video). There the feet can also be labeled automatically.

Do not commit videos or images.
