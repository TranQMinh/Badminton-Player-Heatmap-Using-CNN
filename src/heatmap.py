"""Adds up the seconds each player spends on every part of the court, and draws the heatmap.

Seconds, not frames: a computer that skips frames still gives the right picture.
Both players are always added, each in their own table. The choice "Our side", "Opponent" or "Both"
only decides what is drawn, so changing it while the video runs loses nothing.
"""
import cv2
import numpy as np

from src.court import LENGTH, LINES, NET, WIDTH

CELL = 0.1            # metres
MARGIN = 1.5          # metres around the court, because players step outside the lines
BLUR = 0.30           # metres; spreads each position, similar to the size of a step
SHAPE = (round((LENGTH + 2 * MARGIN) / CELL), round((WIDTH + 2 * MARGIN) / CELL))

VIEWS = {"Our side": ("near",), "Opponent": ("far",), "Both": ("near", "far")}
# x from, x to, y from, y to: the part of the court that each view shows, in metres
AREA = {"Our side": (-0.6, 6.7, 6.4, 14.3), "Opponent": (-0.6, 6.7, -0.9, 7.0), "Both": (-0.6, 6.7, -0.9, 14.3)}

# Little to much time: blue, green, yellow, brown (BGR)
COLORS = np.array([(160, 135, 45), (145, 185, 55), (50, 180, 165), (50, 90, 160)], float)
STOPS = [0, 0.33, 0.66, 1]
PALETTE = np.stack([np.interp(np.linspace(0, 1, 256), STOPS, COLORS[:, c]) for c in range(3)], axis=1)
PALETTE = PALETTE.reshape(256, 1, 3).astype(np.uint8)
# A spot is shown once it has collected as much as 0.3 seconds of standing still gives after the blur.
# Not a share of the maximum: the maximum keeps growing, so spots that already showed would vanish again.
LOWEST = 0.3 / (2 * np.pi * (BLUR / CELL) ** 2)


class Heatmap:
    def __init__(self):
        self.seconds = {"near": np.zeros(SHAPE, np.float32), "far": np.zeros(SHAPE, np.float32)}

    def add(self, side, position, seconds):
        column = int((position[0] + MARGIN) / CELL)
        row = int((position[1] + MARGIN) / CELL)
        if 0 <= row < SHAPE[0] and 0 <= column < SHAPE[1]:
            self.seconds[side][row, column] += seconds

    def copy(self):
        """A snapshot that the window can draw while the next frame is being processed."""
        other = Heatmap()
        other.seconds = {side: table.copy() for side, table in self.seconds.items()}
        return other


def court_xy(point, view, scale):
    """Metres to pixels in the drawing."""
    x0, _, y0, _ = AREA[view]
    return round((point[0] - x0) * scale), round((point[1] - y0) * scale)


def draw(heatmap=None, view="Our side", scale=48, court_color=None, players=None):
    """Draw the heatmap as a BGR image. Without a court color: an empty white court with black lines."""
    x0, x1, y0, y1 = AREA[view]
    width, height = round((x1 - x0) * scale), round((y1 - y0) * scale)
    empty = court_color is None
    background = np.uint8([[(255, 255, 255) if empty else court_color]])
    image = cv2.resize(background, (width, height))        # one pixel made large: faster than np.full
    line_color = (0, 0, 0) if empty else (255, 255, 255)
    thick = max(1, round(scale / 40))
    dash = max(4, round(scale * 0.15))

    if heatmap is not None:
        total = sum(heatmap.seconds[side] for side in VIEWS[view])
        total = cv2.GaussianBlur(total, (0, 0), BLUR / CELL)
        if total.max() > 0:                      # nothing yet: keep the empty court, never divide by 0
            # Pixel (column, row) of the drawing -> cell of the table
            to_table = np.float32([[1 / scale / CELL, 0, (x0 + MARGIN) / CELL - 0.5],
                                   [0, 1 / scale / CELL, (y0 + MARGIN) / CELL - 0.5]])
            seconds = cv2.warpAffine(total, to_table, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            shown = (seconds > LOWEST).astype(np.uint8)
            level = seconds / total.max()        # the color still depends on the maximum
            cv2.copyTo(cv2.applyColorMap((level * 255).astype(np.uint8), PALETTE), shown, image)
            # A light edge, so that blue areas can be seen on a blue court
            edge, _ = cv2.findContours(shown, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(image, edge, -1, (215, 205, 190), 1, cv2.LINE_AA)

    for a, b in LINES:
        cv2.line(image, court_xy(a, view, scale), court_xy(b, view, scale), line_color, thick, cv2.LINE_AA)
    left, net = court_xy((-0.3, NET), view, scale)
    right, _ = court_xy((WIDTH + 0.3, NET), view, scale)
    for x in range(left, right, round(dash * 1.7)):
        cv2.line(image, (x, net), (min(x + dash, right), net), line_color, thick)

    for side in VIEWS[view]:
        if players and players.get(side) is not None:
            draw_dot(image, court_xy(players[side], view, scale), max(4, round(scale / 9)))
    return image


def draw_dot(image, center, radius):
    cv2.circle(image, center, radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (0, 0, 255), -1, cv2.LINE_AA)
