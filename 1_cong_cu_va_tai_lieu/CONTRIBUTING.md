# How we work

Prepared for: **Trần Quang Minh – Meloncheo**

## Rules

- Data work (`tools/`): any tool is allowed, including pretrained models such as YOLO and MediaPipe.
- Models and the program (`notebooks/`, `src/`, `run.py`): trained from scratch, no pretrained models.
- One branch and one pull request per task. Someone else reviews it before it is merged into `main`.
- Every notebook has one owner. To change someone else's notebook, copy it to a new file.
- Foot labels in all three splits are made by a model (`source = auto`), then checked by eye. A row that someone corrects becomes `manual`. The test set is used only once, at the end.
- After making or reviewing data, add a row to `data/data_log.csv` and name the tool that was really used.
- Run `python tools/check_data.py` before opening a pull request.
- The repo will be public, including its full commit history. Do not commit tokens, emails, phone numbers, private messages, or images and videos we are not allowed to use.

## The path of a model

Try it in `notebooks/`, copy the class of the best version to `src/` and its trained weights to `weights/`, then `run.py` uses it.

New notebook: copy `notebooks/template_notebook.ipynb` to `notebooks/court/` or `notebooks/foot/` and name it `<name>_<number>_<task>.ipynb`.

## Tools

How the data is made from start to finish, with every file explained: [docs/data_workflow.md](docs/data_workflow.md).

| File | Purpose |
|---|---|
| `tools/check_data.py` | Check data, notebooks and code before opening a pull request |
| `tools/merge_labels.py` | Merge labels from several people into the shared file |
| `tools/add_images.py` | Add new images in `data/raw/` to `court_images.csv` |
| `tools/review_court.html` | View and correct court points: open in Chrome, choose the `data` folder |
| `tools/review_feet.html` | View, correct and label feet: open in Chrome, choose the `data` folder |
| `tools/label_kit/` | Cut clips from a video and label by hand, see its [README](tools/label_kit/README.md) |
| `tools/autolabel.py` | Label feet automatically with YOLO. Add `--new` for new images |
| `tools/crosscheck_feet.py` | Cross-check foot labels with a second model (MediaPipe) |
| `tools/check_court_lines.py` | Measure how many pixels court points are away from the white lines |
| `tools/augment.py` | Augment train images together with their labels. Try `--trial 30` first |
| `tools/convert_court.py` | Convert Roboflow labels to CSV (already run, kept so it can be repeated) |

Extra packages for labeling: `pip install -r requirements-label.txt`
