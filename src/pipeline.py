"""Connects the parts: court -> feet -> tracking -> heatmap, frame by frame.

    Analyzer   one frame in, one Result out. Knows nothing about windows or playing speed.
    Replay     used like an Analyzer, but repeats the results of an earlier run without the models.
    Player     a background thread that reads a video at its own speed and feeds one of the two.
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from src.court import project
from src.footnet import position
from src.heatmap import VIEWS, Heatmap, draw
from src.tracking import Tracker

CHECK_EVERY = 0.5     # seconds of video between two checks that the court is still in place
LONGEST_STEP = 0.5    # seconds; a longer gap between two frames is not counted as time on court


@dataclass
class Result:
    """Everything the window needs to draw one moment. Frame and heatmap always belong together."""
    frame: np.ndarray
    heatmap: Heatmap
    court_color: np.ndarray | None = None          # None = court not found yet
    players: dict = field(default_factory=dict)    # side -> position in metres
    dots: dict = field(default_factory=dict)       # side -> position in pixels of the frame
    message: str = ""
    fps: float | None = None
    time: float = 0.0                              # of this frame in the video, in seconds
    step: float = 0.0                              # seconds added to the heatmap for each player


class Analyzer:
    def __init__(self, court_finder, foot_finder=None):
        self.court_finder, self.foot_finder = court_finder, foot_finder
        self.reset()

    def reset(self):
        """Forget everything about the previous video."""
        self.heatmap = Heatmap()
        self.trackers = {"near": Tracker(), "far": Tracker()}
        self.court = self.court_color = None
        self.next_check = 0.0
        self.misses = 0
        self.time = None
        self.moments = []              # every Result without its frame and heatmap, for Replay

    def _update_court(self, frame, now):
        if now < self.next_check:
            return
        self.next_check = now + CHECK_EVERY
        if self.court is not None:
            if self.court_finder.still_there(frame, self.court):
                self.misses = 0
                return
            self.misses += 1
            if self.misses < 2:        # one bad check can be a player or a graphic over the lines
                return
        self.court = self.court_finder.find(frame)
        self.misses = 0
        if self.court is not None:
            self.court_color = self.court.color

    def process(self, frame, now):
        """now = time of this frame in the video, in seconds."""
        step = 0.0 if self.time is None else min(now - self.time, LONGEST_STEP)
        self.time = now
        self._update_court(frame, now)

        players, dots, message = {}, {}, ""
        if self.court is None:
            message = "Looking for the court..."
        elif self.foot_finder is None:
            message = "Court found. No foot model yet, so the heatmap stays empty"
        else:
            for side, feet in self.foot_finder.find(frame).items():
                where = self.trackers[side].update(now, position(feet, side, self.court))
                if where is not None:
                    self.heatmap.add(side, where, step)
                    players[side] = where
                    dots[side] = project(self.court.to_pixels, [where])[0]
        result = Result(frame, self.heatmap.copy(), self.court_color, players, dots, message, time=now, step=step)
        self.moments.append(replace(result, frame=None, heatmap=None))
        return result

    @property
    def searching(self):
        return self.court is None


class Replay:
    """Repeats a finished run: the same dots, and the same seconds added to an empty heatmap."""
    searching = False

    def __init__(self, moments):
        self.moments = moments
        self.reset()

    def reset(self):
        self.heatmap = Heatmap()
        self.next = 0

    def process(self, frame, now):
        # Usually one moment per frame. More when frames were skipped, so that no seconds are lost
        while self.next < len(self.moments) and (self.next == 0 or self.moments[self.next].time <= now):
            moment = self.moments[self.next]
            for side, where in moment.players.items():
                self.heatmap.add(side, where, moment.step)
            self.next += 1
        return replace(self.moments[self.next - 1], frame=frame, heatmap=self.heatmap.copy())


class Player(threading.Thread):
    """Plays one video. The newest Result is always in `latest`; `finished` is set after the last frame.

    analyzer = an Analyzer or a Replay.
    """

    def __init__(self, path, analyzer):
        super().__init__(daemon=True)
        self.path, self.analyzer = Path(path), analyzer
        self.latest = None
        self.error = None
        self.finished = False
        self._stop_asked = threading.Event()
        self._going = threading.Event()        # not set = paused
        self._going.set()

    def pause(self):
        """Holds the video after the current frame. Nothing is added to the heatmap until resume()."""
        self._going.clear()

    def resume(self):
        self._going.set()

    def stop(self):
        self._stop_asked.set()
        self._going.set()                      # a paused thread must wake up to stop
        if self.is_alive():
            self.join(timeout=5)

    def run(self):
        try:
            self._play()
        except Exception as problem:           # shown in the window instead of a silent, frozen program
            self.error = f"{type(problem).__name__}: {problem}"
        self.finished = True

    def _play(self):
        video = cv2.VideoCapture(str(self.path))
        try:
            ok, frame = video.read()
            if not ok:
                self.error = f"Cannot read {self.path.name} as a video"
                return
            rate = video.get(cv2.CAP_PROP_FPS)
            if not 1 <= rate <= 240:            # some files do not store it
                rate = 30.0
            self.analyzer.reset()
            index, start, done = 0, time.perf_counter(), deque(maxlen=30)
            while ok and not self._stop_asked.is_set():
                began = time.perf_counter()
                result = self.analyzer.process(frame, index / rate)
                now = time.perf_counter()
                if self.analyzer.searching:
                    start += now - began        # do not skip frames because of the search for the court
                done.append(now)
                if len(done) > 1:
                    result.fps = (len(done) - 1) / (done[-1] - done[0])
                self.latest = result

                # Too fast: wait for the next frame. Too slow: skip frames and take the newest one.
                index += 1
                wait = start + index / rate - time.perf_counter()
                if wait > 0:
                    self._stop_asked.wait(wait)
                if not self._going.is_set():
                    began = time.perf_counter()
                    self._going.wait()
                    start += time.perf_counter() - began      # so that the pause does not count as being slow
                    done.clear()
                while start + (index + 1) / rate < time.perf_counter() and video.grab():
                    index += 1
                ok, frame = video.read()
        finally:
            video.release()


def save_heatmaps(result, video_path, folder="runs/heatmaps"):
    """One image per view. Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        image = draw(result.heatmap, view, 100, result.court_color)
        name = f"{Path(video_path).stem}_{view.lower().replace(' ', '_')}.png"
        cv2.imencode(".png", image)[1].tofile(folder / name)      # cv2.imwrite fails on accents in Windows paths
    return folder
