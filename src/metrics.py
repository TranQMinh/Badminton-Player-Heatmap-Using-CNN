"""Error measures shared by everybody, so that two models can be compared.

Pixels: mean distance between predicted and labeled points on a 512x288 image, visible points only.
Example: predicted (0.50, 0.40), label (0.51, 0.42).
    across 0.01 x 512 = 5.12    down 0.02 x 288 = 5.76    error = sqrt(5.12^2 + 5.76^2) = 7.71 px
"""
import numpy as np

from src.court import LENGTH, WIDTH, project


def pixel_error(predicted, labeled, visible=None):
    """predicted, labeled: (..., 2) with coordinates from 0 to 1. visible: (...) with 0 or 1."""
    distance = np.linalg.norm((np.asarray(predicted) - np.asarray(labeled)) * [512, 288], axis=-1)
    if visible is None:
        return float(distance.mean())
    visible = np.asarray(visible) > 0
    return float(distance[visible].mean()) if visible.any() else float("nan")


# Places spread over the whole court, in metres
GRID = np.array([[x, y] for y in np.linspace(0, LENGTH, 15) for x in np.linspace(0, WIDTH, 7)])


def court_error(to_metres, true_to_pixels):
    """Mean distance in metres between a place on the court and where the found court puts it."""
    return float(np.linalg.norm(project(to_metres, project(true_to_pixels, GRID)) - GRID, axis=1).mean())
