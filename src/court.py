"""Finds the court in a frame. Result: a 3x3 homography from pixels to metres.

Two steps:
    1. CourtNet guesses the 20 court points. They are roughly right, often off by more than half a metre.
    2. The guessed court is moved until its lines lie on the white lines of the image.
Step 2 also gives a score from 0 to 1: the share of the court lines that really lie on a white line.
A wrong court scores low, so the program can tell when it has not found the court.

Metres: x from 0 to 6.10, left to right. y from 0 to 13.40, far to near. The net is at y = 6.70.
"""
from itertools import product

import cv2
import numpy as np

X = [0, 0.46, 3.05, 5.64, 6.10]             # x1 to x5
Y = [0, 0.76, 4.72, 8.68, 12.64, 13.40]     # y1 to y6
WIDTH, LENGTH, NET = 6.10, 13.40, 6.70

# Same order as the CourtNet output
POINTS = ["x1y1", "x2y1", "x3y1", "x4y1", "x5y1", "x1y2", "x5y2", "x1y3", "x3y3", "x5y3",
          "x1y4", "x3y4", "x5y4", "x1y5", "x5y5", "x1y6", "x2y6", "x3y6", "x4y6", "x5y6"]
POINTS_M = np.array([[X[int(p[1]) - 1], Y[int(p[3]) - 1]] for p in POINTS])
CORNERS_M = np.float32([[0, 0], [WIDTH, 0], [WIDTH, LENGTH], [0, LENGTH]])

# Painted lines, as pairs of end points in metres. The centre line stops at the short service lines.
LINES = [((x, 0), (x, LENGTH)) for x in X if x != 3.05]
LINES += [((0, y), (WIDTH, y)) for y in Y]
LINES += [((3.05, 0), (3.05, 4.72)), ((3.05, 8.68), (3.05, LENGTH))]

SIZE = (1024, 576)      # the lines are searched on an image of this size
GOOD = 0.90             # validation images: right courts scored 0.93 or more, wrong ones 0.89 or less
CONTRAST = 18           # a line must be this much brighter than the floor around it (0-255)
FAR_AWAY = 20           # pixels; everything further from a white line counts the same


def _sample_lines(step=0.12):
    """Points every 12 cm along all painted lines."""
    points = []
    for a, b in LINES:
        a, b = np.array(a, float), np.array(b, float)
        count = int(np.linalg.norm(b - a) / step)
        points.append(a + np.linspace(0, 1, count)[:, None] * (b - a))
    return np.concatenate(points)


SAMPLES = _sample_lines()


def project(homography, points):
    """Apply a 3x3 homography to an (N, 2) array of points."""
    return cv2.perspectiveTransform(np.asarray(points, np.float64)[None], homography)[0]


def _lines_at(corners):
    """Where the painted lines fall in the image when the 4 court corners are at `corners`."""
    return project(cv2.getPerspectiveTransform(CORNERS_M, corners.astype(np.float32)), SAMPLES)


def _read(image, points):
    """Value of the image at positions that are not whole pixels."""
    p = points.astype(np.float32).reshape(1, -1, 2)
    return cv2.remap(image, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def _line_distance(image, corners, margin):
    """For every pixel: distance to the nearest white line pixel in and around the guessed court."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Top-hat keeps thin bright shapes (lines) and removes wide ones (shirts, adverts, floor)
    thin = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    centre = corners.mean(0)
    area = centre + (corners - centre) * 1.02 + np.sign(corners - centre) * margin
    near_court = np.zeros_like(gray)
    cv2.fillConvexPoly(near_court, area.astype(np.int32), 1)
    white = (thin > CONTRAST).astype(np.uint8) & near_court
    return np.minimum(cv2.distanceTransform(1 - white, cv2.DIST_L2, 5), FAR_AWAY)


def _score(distance, corners, tolerance=1.5):
    """1 = every court line lies on a white line, 0 = none does."""
    p = _lines_at(corners)
    inside = (p[:, 0] >= 0) & (p[:, 0] < SIZE[0]) & (p[:, 1] >= 0) & (p[:, 1] < SIZE[1])
    hit = np.exp(-(_read(distance, p) / tolerance) ** 2 / 2)
    return float((hit * inside).sum() / max(inside.sum(), 0.6 * len(p)))


def _slide(distance, corners, steps=15):
    """Move the 4 corners step by step so that the lines get closer to white pixels (Gauss-Newton)."""
    corners = corners.astype(float).copy()
    slope_x = cv2.Sobel(distance, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    slope_y = cv2.Sobel(distance, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    reach = 4.0
    for _ in range(steps):
        p = _lines_at(corners)
        d, sx, sy = _read(distance, p), _read(slope_x, p), _read(slope_y, p)
        weight = np.exp(-(d / reach) ** 2 / 2)            # points far from any line (hidden by a player) count less
        jacobian = np.empty((len(p), 8))                  # how each distance changes when a corner moves
        for i in range(8):
            nudge = np.zeros(8)
            nudge[i] = 0.5
            moved = (_lines_at(corners + nudge.reshape(4, 2)) - p) / 0.5
            jacobian[:, i] = sx * moved[:, 0] + sy * moved[:, 1]
        a = jacobian.T @ (weight[:, None] * jacobian) + 5e-4 * len(p) * np.eye(8)
        move = np.clip(np.linalg.solve(a, jacobian.T @ (weight * d)), -6, 6)
        corners -= move.reshape(4, 2)
        reach = max(1.5, reach * 0.85)
        if np.abs(move).max() < 0.05:
            break
    return corners


def _centre_distance(distance):
    """Like the distance to a white line, but 0 only in the middle of the line, not over its whole width."""
    ridge = cv2.GaussianBlur((distance == 0).astype(np.float32), (0, 0), 1)
    highest = cv2.dilate(ridge, np.ones((9, 9)))
    return (1 - ridge / np.maximum(highest, 0.05)) * 4


def _refine_best(distance, starts, keep):
    """Slide the first start and the `keep` most promising others. Returns the best (corners, score)."""
    order = np.argsort([-_score(distance, s, tolerance=4) for s in starts])[:keep]
    slid = [_slide(distance, starts[i]) for i in dict.fromkeys([0, *order.tolist()])]
    scores = [_score(distance, c) for c in slid]
    return slid[int(np.argmax(scores))], max(scores)


def _random_starts(corners, tries, shift, zoom, noise):
    """The guess itself, then `tries` copies that are moved, zoomed and bent a little."""
    rng = np.random.default_rng(0)
    centre = corners.mean(0)
    return [corners] + [(corners - centre) * (1 + rng.normal(0, zoom, 2)) + centre
                        + rng.normal(0, 1, 2) * shift + rng.normal(0, noise, (4, 2)) for _ in range(tries)]


def _neighbour_lines(corners):
    """The same court with some sides moved to the next parallel line.

    A side line is 46 cm from the next line and a back line 76 cm, so a fit can stop at the wrong one of the two.
    """
    to_pixels = cv2.getPerspectiveTransform(CORNERS_M, corners.astype(np.float32))
    return [project(to_pixels, [[left, far], [WIDTH + right, far], [WIDTH + right, LENGTH + near], [left, LENGTH + near]])
            for left, right, far, near in product((0, 0.46, -0.46), (0, 0.46, -0.46), (0, 0.76, -0.76), (0, 0.76, -0.76))]


def fit_to_lines(image, corners):
    """Improve the guessed corners. image has size SIZE. Returns (corners, score)."""
    # 1. A quick search close to the guess. Enough for almost every video.
    distance = _line_distance(image, corners, margin=(25, 30))
    best, score = _refine_best(distance, _random_starts(corners, 300, (10, 18), 0.05, 4), keep=8)
    # 2. A wider search, for when the guess was far off
    if score < GOOD:
        distance = _line_distance(image, corners, margin=(60, 70))
        best, score = max((best, score), _refine_best(distance, _random_starts(corners, 2000, (20, 30), 0.10, 10), keep=30),
                          key=lambda found: found[1])
    # 3. A side can lie on the wrong one of two parallel lines, and still score just above GOOD. Try the others.
    for _ in range(3):
        distance = _line_distance(image, best, margin=(60, 70))
        other, other_score = _refine_best(distance, _neighbour_lines(best), keep=12)
        if other_score <= score + 0.005:
            break
        best, score = other, other_score
    if score >= GOOD:
        best = _slide(_centre_distance(_line_distance(image, best, margin=(25, 30))), best)
    return best, score


class Court:
    """One found court."""

    def __init__(self, corners, score, frame):
        self.corners, self.score = corners, score         # corners on an image of size SIZE
        zoom = np.array([frame.shape[1] / SIZE[0], frame.shape[0] / SIZE[1]])
        self.to_metres = cv2.getPerspectiveTransform((corners * zoom).astype(np.float32), CORNERS_M)
        self.to_pixels = np.linalg.inv(self.to_metres)
        inside = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(inside, (corners * zoom).astype(np.int32), 1)
        # Median: players, lines and logos cover less than half of the court, so they do not change it
        self.color = np.median(frame[inside == 1], axis=0) if inside.any() else np.array([120, 160, 120])


class CourtFinder:
    def __init__(self, model):
        self.model = model

    def guess(self, frame):
        """The 4 corners from CourtNet alone, on an image of size SIZE."""
        points = self.model(frame).reshape(20, 2) * SIZE
        homography, _ = cv2.findHomography(POINTS_M, points.astype(np.float64), 0)
        return project(homography, CORNERS_M)

    def find(self, frame):
        """A Court, or None when no court fits the white lines well enough."""
        image = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        corners, score = fit_to_lines(image, self.guess(frame))
        return Court(corners, score, frame) if score >= GOOD else None

    def still_there(self, frame, court):
        """False when the lines have left their place: the camera moved or the scene changed."""
        image = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        return _score(_line_distance(image, court.corners, (25, 30)), court.corners) >= GOOD - 0.1
