"""Draws the whole window as one picture. Tkinter only shows it, and Record saves the same picture.

The text is drawn here too, with the font in src/fonts. The tkinter of Anaconda can only draw jagged text.

All sizes are written for a window of 1250 x 571. For another window every size is multiplied by the same
number, `unit`, so the video, the heatmap and the text grow together and keep their proportions.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.court import LENGTH, NET, WIDTH
from src.heatmap import AREA, VIEWS, court_xy, draw, draw_dot

FONT = Path(__file__).resolve().parent / "fonts" / "Inter-Regular.otf"
SIZE = (1250, 571)
# x, y, width, height
VIDEO = (37, 78, 675, 675 * 9 / 16)
BAR = (37, 78 + 675 * 9 / 16, 675, 26)    # below the video, with the pause sign
MAP = (874, 78, 351, 443)                 # "Our side" uses the full width, "Both" the full height
VIEW_LIST = (976, 42, 147, 29)            # the list to choose the view
VIDEO_LIST = (224.5, 42, 300, 29)         # the list to choose a video
MOST_VIDEOS = 12                          # that fit in the open list
BUTTON = (125, 32)                        # five buttons and four gaps are as wide as the video
GAP = 12.5
FPS = (721, 311, 120, 28)
ARROW = [(731, 256), (799, 256), (799, 238), (832, 268), (799, 298), (799, 280), (731, 280)]

BLACK, GREY, WHITE = (0, 0, 0), (150, 150, 150), (255, 255, 255)      # BGR
BUTTON_COLOR, HOVER_COLOR, CHOSEN_COLOR = (240, 240, 240), (222, 222, 222), (250, 226, 208)
BLUE, RED = (196, 114, 68), (0, 0, 230)


@lru_cache(maxsize=300)
def text_mask(text, pixels):
    """The text as numbers from 0 (no ink) to 1 (full ink)."""
    font = ImageFont.truetype(str(FONT), pixels)
    image = Image.new("L", (int(font.getlength(text)) + 3, sum(font.getmetrics())))
    ImageDraw.Draw(image).text((1, 0), text, fill=255, font=font)
    return np.asarray(image, np.float32)[:, :, None] / 255


@lru_cache(maxsize=300)
def shorten(text, width, size=15):
    """Cuts a long file name, so that it fits in `width` (for a window of 1250 x 571)."""
    font = ImageFont.truetype(str(FONT), size)
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "...") > width:
        text = text[:-1]
    return text + "..."


def fit(image, width, height):
    """Resize without stretching; the rest is white. Returns the picture, the zoom and the offset."""
    zoom = min(width / image.shape[1], height / image.shape[0])
    w, h = round(image.shape[1] * zoom), round(image.shape[0] * zoom)
    if width - w <= 2 and height - h <= 2:                   # only rounding: no thin white line
        w, h = width, height
    left, top = (width - w) // 2, (height - h) // 2
    box = np.full((height, width, 3), 255, np.uint8)
    method = cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR
    box[top:top + h, left:left + w] = cv2.resize(image, (w, h), interpolation=method)
    return box, zoom, (left, top)


class Screen:
    """What the window shows. Change the values below, then call draw()."""

    def __init__(self):
        self.result = None                # pipeline.Result, None = no video yet
        self.view = "Our side"
        self.videos = []                  # names in the list of videos
        self.video = None                 # name of the video that was chosen
        self.open_list = None             # "views" or "videos" while that list is open
        self.running = False              # blue arrow while a video plays
        self.paused = False
        self.fps = None
        self.message = ""
        self.buttons = []                 # (name, text, enabled) from left to right
        self.pointer = None               # name of what is under the mouse. In a list: (list, item)
        self.areas = {}                   # name -> box in pixels, filled by draw()

    def at(self, x, y):
        """Name of the button or list item at this pixel. The last one drawn lies on top."""
        for name, (x0, y0, x1, y1) in reversed(self.areas.items()):
            if x0 <= x < x1 and y0 <= y < y1:
                return name
        return None

    def draw(self, width, height):
        self.unit = min(width / SIZE[0], height / SIZE[1])
        self.offset = (width - SIZE[0] * self.unit) / 2, (height - SIZE[1] * self.unit) / 2
        self.picture = np.full((height, width, 3), 255, np.uint8)
        self.areas = {}
        self._video()
        self._bar()
        self._arrow()
        self._map()
        self._buttons()
        self._list("videos", VIDEO_LIST, self.video or "Uploaded videos", self.videos[:MOST_VIDEOS], self.video)
        self._list("views", VIEW_LIST, self.view, list(VIEWS), self.view)
        return self.picture

    def moving(self):
        """Boxes in pixels that hold everything a new frame changes: the video, the heatmap and the FPS."""
        return [self._pixels(VIDEO), self.map_box, self._pixels(FPS)]

    # ---------- the parts ----------

    def _video(self):
        x, y, w, h = VIDEO
        self._text(x + w / 2, 24, "Video", 17)
        x0, y0, x1, y1 = self._pixels(VIDEO)
        if self.result is not None:
            box, zoom, (left, top) = fit(self.result.frame, x1 - x0, y1 - y0)
            for u, v in self.result.dots.values():
                draw_dot(box, (round(u * zoom) + left, round(v * zoom) + top), max(4, round(5 * self.unit)))
            self.picture[y0:y1, x0:x1] = box
        cv2.rectangle(self.picture, (x0, y0), (x1 - 1, y1 - 1), BLACK, self._line())

    def _bar(self):
        """Two lines = press to pause, a triangle = press to go on. Grey while no video plays."""
        x, y, w, h = BAR
        ready = self.running and self.result is not None
        x0, y0, x1, y1 = self._pixels(BAR)
        cv2.rectangle(self.picture, (x0, y0), (x1 - 1, y1 - 1),
                      HOVER_COLOR if ready and self.pointer == "pause" else BUTTON_COLOR, -1)
        cv2.rectangle(self.picture, (x0, y0), (x1 - 1, y1 - 1), BLACK, self._line())
        if ready:
            self.areas["pause"] = (x0, y0, x1, y1)
        if ready and not self.paused:
            shapes = [[(-6, -7), (-2, -7), (-2, 7), (-6, 7)], [(2, -7), (6, -7), (6, 7), (2, 7)]]
        else:
            shapes = [[(-5, -8), (8, 0), (-5, 8)]]
        for shape in shapes:
            points = np.array([self._point(x + w / 2 + dx, y + h / 2 + dy) for dx, dy in shape])
            cv2.fillPoly(self.picture, [np.rint(points * 16).astype(np.int32)], BLACK if ready else GREY,
                         cv2.LINE_AA, shift=4)

    def _arrow(self):
        points = np.array([self._point(x, y) for x, y in ARROW])
        self._shape(points, BLUE if self.running and not self.paused else (204, 204, 204))
        self._text(FPS[0] + FPS[2] / 2, FPS[1] + FPS[3] / 2, "FPS: --" if self.fps is None else f"FPS: {self.fps:.0f}", 17)

    def _map(self):
        x, y, w, h = MAP
        self._text(x + w / 2, 24, "Heatmap", 17)
        x0, x1, y0, y1 = AREA[self.view]
        scale = min(w / (x1 - x0), h / (y1 - y0)) * self.unit         # pixels per metre
        if self.result is None:
            image = draw(None, self.view, scale)
        else:
            image = draw(self.result.heatmap, self.view, scale, self.result.court_color, self.result.players)
        height, width = image.shape[:2]
        left, top = self._point(x + w / 2, y).astype(int)
        left -= width // 2
        self.picture[top:top + height, left:left + width] = image
        right, bottom = left + width - 1, top + height - 1
        self.map_box = int(left), int(top), int(right) + 1, int(bottom) + 1
        line, tick = self._line(), round(5 * self.unit)
        cv2.rectangle(self.picture, (left, top), (right, bottom), BLACK, line)

        for metres, text in [(0, "0"), (WIDTH / 2, "3.05"), (WIDTH, "6.1 m")]:
            px = left + court_xy((metres, 0), self.view, scale)[0]
            cv2.line(self.picture, (px, bottom), (px, bottom + tick), BLACK, line)
            self._text_at(px, bottom + 14 * self.unit, text, 11.5)
        for metres, text in [(0, "0"), (NET, "6.7 (net)"), (LENGTH, "13.4 m")]:
            if y0 <= metres <= y1:
                py = top + court_xy((0, metres), self.view, scale)[1]
                cv2.line(self.picture, (left - tick, py), (left, py), BLACK, line)
                self._text_at(left - 9 * self.unit, py, text, 11.5, align="right")

    def _buttons(self):
        x, y, w, h = VIDEO
        below = BAR[1] + BAR[3]
        if self.result is None and not self.running:                   # empty: one button inside the video box
            self._button("browse", "Browse file...", (x + w / 2 - 72, y + h / 2 - 19, 144, 38), 17)
        row = [button for button in self.buttons if button[0] not in self.areas]
        left = x + w / 2 - (len(row) * (BUTTON[0] + GAP) - GAP) / 2
        for i, (name, text, enabled) in enumerate(row):
            self._button(name, text, (left + i * (BUTTON[0] + GAP), below + 14, *BUTTON), 15, enabled)
        self._text(x + w / 2, below + 66, self.message, 13, color=(70, 70, 70))

    def _list(self, name, box, text, items, chosen):
        x, y, w, h = box
        self._button(name, "", box)
        self._text(x + 10, y + h / 2, shorten(text, w - 45), 15, align="left")
        self._shape(np.array([self._point(x + w - 21 + dx, y + h / 2 + dy) for dx, dy in [(-4.5, -4), (4.5, -4), (0, 5)]]),
                    BLACK)
        if self.open_list != name:
            return
        if not items:
            items = ["Put videos in the folder videos"]
        marked = self.pointer if self.pointer in [(name, item) for item in items] else (name, chosen)
        for i, item in enumerate(items):
            x0, y0, x1, y1 = self.areas[name, item] = self._pixels((x, y + (i + 1) * h, w, h))
            cv2.rectangle(self.picture, (x0, y0), (x1, y1), CHOSEN_COLOR if marked == (name, item) else WHITE, -1)
            cv2.rectangle(self.picture, (x0, y0), (x1, y1), BLACK, self._line())
            self._text(x + 10, y + (i + 1.5) * h, shorten(item, w - 20), 15, align="left")

    # ---------- small helpers ----------

    def _point(self, x, y):
        return np.array([x, y]) * self.unit + self.offset

    def _pixels(self, box):
        x, y, w, h = box
        return tuple(int(v) for v in np.rint([*self._point(x, y), *self._point(x + w, y + h)]))

    def _line(self):
        return max(1, round(self.unit))

    def _shape(self, points, color):
        """A filled polygon with a black edge and smooth sides (shift=4: coordinates in 1/16 pixel)."""
        points = [np.rint(points * 16).astype(np.int32)]
        cv2.fillPoly(self.picture, points, color, cv2.LINE_AA, shift=4)
        cv2.polylines(self.picture, points, True, BLACK, self._line(), cv2.LINE_AA, shift=4)

    def _button(self, name, text, box, size=15, enabled=True):
        x0, y0, x1, y1 = self._pixels(box)
        r = 4 * self.unit
        corners = [(x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)]
        angles = np.radians([[start + a for a in range(0, 91, 15)] for _, _, start in corners])
        points = np.array([(x + r * np.cos(a), y + r * np.sin(a)) for (x, y, _), row in zip(corners, angles) for a in row])
        self._shape(points, HOVER_COLOR if enabled and self.pointer == name else BUTTON_COLOR)
        self._text(box[0] + box[2] / 2, box[1] + box[3] / 2, text, size, BLACK if enabled else GREY)
        if enabled:
            self.areas[name] = (x0, y0, x1, y1)

    def _text(self, x, y, text, size, color=BLACK, align="center"):
        self._text_at(*self._point(x, y), text, size, color, align)

    def _text_at(self, px, py, text, size, color=BLACK, align="center"):
        """py = middle of the line. Text that does not fit in the window is cut off."""
        if not text:
            return
        mask = text_mask(text, max(9, round(size * self.unit)))
        h, w = mask.shape[:2]
        left = round(px - {"left": 0, "center": w / 2, "right": w}[align])
        top = round(py - h / 2)
        left, top = max(left, 0), max(top, 0)
        part = self.picture[top:top + h, left:left + w]
        mask = mask[:part.shape[0], :part.shape[1]]
        part[:] = part * (1 - mask) + np.array(color, np.float32) * mask + 0.5
