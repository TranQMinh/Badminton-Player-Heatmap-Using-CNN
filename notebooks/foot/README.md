# Foot notebooks (FootNet)

Input: an image. Output: both feet of the near and the far player, so 2 players × 2 feet × (u, v) = 8 numbers. Labels: `data/labels.csv`; the columns are explained in [data/README.md](../../data/README.md).

Foot 1 is the left foot in the image. When only one foot of a player is visible (39 rows at the moment), it is always stored as foot 1, whichever side it is on. In 8 more rows no foot is visible. The simplest choice is to leave these rows out of the loss.

To start a new notebook, copy `notebooks/template_notebook.ipynb` here and name it `<name>_<number>_<task>.ipynb`, for example `minh_01_baseline_cnn.ipynb`. Everyone counts their own numbers.

## Results

Mean error on the val set, in pixels on a 512×288 image. The error is measured per foot, not at the midpoint. Failed attempts are listed too, because the report needs them.

| Notebook | Author | Data | Val error (px) | Notes |
|---|---|---|---|---|
| To beat: always predict the mean position | | original_v1 | 36.7 | near 39.8, far 33.4. A model must be below this |
