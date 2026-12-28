# Court notebooks (CourtNet)

Input: an image. Output: 20 court line intersections, so 40 numbers. Labels: `data/court_points.csv`, explained in [data/README.md](../../data/README.md).

**Final model:** progressive training with augmented images, seed 1, saved as `weights/courtnet.pt`. In the program it is off by 3.1 px (0.18 m), and by 0.03 m after `src/court.py` fits the court to the white lines.

## Results

Mean error on the 151 validation images, in pixels on a 512×288 image. Lower is better. The test set is not used.

| Step | Notebook | Training images | Val error (px) |
|---|---|---|---|
| 0 | To beat: always predict the average position | | 17.4 |
| 1 | `minh_01_baseline_cnn` | 1,197 original | 7.6 |
| 2 | [`basic_cnn/`](basic_cnn/00.Summary.ipynb), 21 notebooks | 1,197 original | 7.5 to 9.0 |
| 3 | [`basic_cnn_aug/`](basic_cnn_aug/README.md), 4 models | + 11,970 augmented | **3.6** to 5.7 |

1. **First CNN.** 512×288 images, BatchNorm, learning rate 1e-4, 20 epochs, 1 run. The train error is only 1.0 px: overfitting. In the program it is off by 0.59 m, and by 0.03 m after fitting to the white lines. Weakest on rare camera angles and court colors.
2. **One change per notebook:** conv layers, training techniques, dense layers. 256×144 images, mean of 3 to 5 runs. The plain model with 5 conv layers gives 8.1. Nothing clearly beats it, because another seed alone moves the error by up to 2.6 px.
3. **Augmented images.** The same 5-layer model falls from 8.1 to 4.4, the largest gain of all steps. Progressive training is the lowest with 3.6.

An earlier version of the first CNN could not even learn 8 images by heart (11.8 px): it predicted coordinates from 0 to 1 directly, and almost all neurons died. Scaling the coordinates with a z-score and lowering the learning rate fixed it (0.3 px).

Notebooks written by Claude. Steps 1 and 2 were also run by Claude, step 3 by Hiếu on Colab.

## New notebook

Copy `notebooks/template_notebook.ipynb` here and name it `<name>_<number>_<task>.ipynb`, for example `minh_02_unet.ipynb`. Everyone counts their own numbers. Add failed attempts to the table too.
