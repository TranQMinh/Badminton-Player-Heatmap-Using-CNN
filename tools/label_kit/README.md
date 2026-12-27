# Get images from a video and label them

Needs ffmpeg and `pip install -r requirements-label.txt`.

1. Fill in `cuts.csv`, one row per rally. See the example in `examples/cuts_example.csv`.

| Column | What to write |
|---|---|
| match | Match name, only plain letters and digits, for example `match01` |
| link | Video link, or the path of a file on your computer |
| start, end | Start and end of the rally as minutes:seconds, for example `1:05` |
| court_color | Color of the court |
| split | `train`, `val` or `test`. One match belongs to one split only |

2. In this folder, run `python cut_clips.py cuts.csv`. The images are written to `frames/`.
3. Open `label.html` in Chrome, choose the `frames` folder, label the court and the feet (one point per foot), then click Download CSV.

Use only singles rallies filmed by a fixed camera behind the court. Do not commit videos or images.
