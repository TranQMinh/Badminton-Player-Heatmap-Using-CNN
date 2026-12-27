# Court notebooks (CourtNet)

Input: an image. Output: 20 court line intersections. Labels: `data/court_points.csv`.

To start a new notebook, copy `notebooks/template_notebook.ipynb` here and name it `<name>_<number>_<task>.ipynb`, for example `minh_01_baseline_cnn.ipynb`. Everyone counts their own numbers.

## Results

Mean error on the val set, in pixels on a 512×288 image. Failed attempts are listed too, because the report needs them.

| Notebook | Author | Data | Val error (px) | Notes |
|---|---|---|---|---|
| To beat: always predict the mean position | | original_v1 | 17.4 | A model must be below this |
| `minh_01_baseline_cnn` | Written and run by Claude | original_v1 | 7.6 | 20 epochs, train error 1.0: overfitting. On the court: mean 0.66 m, near half 0.29 m, far half 1.03 m. Weakest on rare camera angles and court colors |
