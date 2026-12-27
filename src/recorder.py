"""Saves what the window shows as a video file, at the speed at which it was seen.

With the program ffmpeg the video is H.264: about 1 to 2 MB for 20 seconds. Without it OpenCV writes the older
MPEG-4, which is several times larger. `pip install imageio-ffmpeg` brings ffmpeg on every system.
"""
import queue
import shutil
import subprocess
import threading
from pathlib import Path

import cv2

from src.screen import fit

FPS = 30
WIDEST = 1920         # pixels; a 4K window is made smaller, the text stays readable


def find_ffmpeg():
    """Path of an ffmpeg that can write H.264, or None."""
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        path = shutil.which("ffmpeg")
    try:
        known = path and subprocess.run([path, "-hide_banner", "-encoders"], stdin=subprocess.DEVNULL,
                                        capture_output=True, **NO_CONSOLE).stdout
    except OSError:
        return None
    return path if known and b"libx264" in known else None


NO_CONSOLE = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}      # no black window on Windows


class FfmpegWriter:
    """Used like cv2.VideoWriter: the pictures go to ffmpeg through a pipe."""

    def __init__(self, ffmpeg, path, size):
        self.process = subprocess.Popen(
            [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, **NO_CONSOLE)

    def write(self, picture):
        self.process.stdin.write(picture.tobytes())

    def release(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise OSError("ffmpeg could not finish the video")


class Recorder(threading.Thread):
    """Writes in its own thread, so that the window stays smooth."""

    def __init__(self, path, picture, now, ffmpeg=None):
        """picture = the first picture, it sets the size of the video. now = time in seconds."""
        super().__init__(daemon=True)
        self.path, self.start_time, self.count, self.error = Path(path), now, 0, None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        height, width = picture.shape[:2]
        zoom = min(1, WIDEST / width)
        self.size = round(width * zoom) // 2 * 2, round(height * zoom) // 2 * 2       # must be even numbers
        if ffmpeg:
            self.writer = FfmpegWriter(ffmpeg, path, self.size)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.size)
            if not self.writer.isOpened():
                raise OSError(f"Cannot write {path}")
        self.waiting = queue.Queue(maxsize=8)        # few, because one 4K picture takes 18 MB
        self.start()
        self.add(picture, now)

    def add(self, picture, now):
        """Repeats the picture when the window is slow, leaves it out when the window is fast."""
        due = int((now - self.start_time) * FPS) + 1
        if due > self.count:
            self.waiting.put((picture, due - self.count))
            self.count = due

    def run(self):
        while (item := self.waiting.get()) is not None:
            if self.error:
                continue                             # keep emptying the queue, or add() would wait forever
            picture, times = item
            try:
                picture = fit(picture, *self.size)[0]
                for _ in range(times):
                    self.writer.write(picture)
            except (OSError, cv2.error) as problem:
                self.error = problem
        try:
            self.writer.release()
        except OSError as problem:
            self.error = self.error or problem

    def close(self):
        """Waits until everything is written. Afterwards `error` says if something went wrong."""
        self.waiting.put(None)
        self.join()
