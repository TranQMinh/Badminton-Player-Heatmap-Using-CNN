"""The program window: mouse, buttons, resizing. What it looks like is in src/screen.py.

    Uploaded videos  a list of the videos in the folder videos/, and of the files opened with Browse
    Browse file...   choose any video and run it
    Bar below video  pause (two lines) and go on (triangle), in a run and in a replay
    Replay           play the video again with the saved results of the last run, without the models
    Run again        forget the results and detect everything again on the same video
    Record           save what the window shows as a video, until the button is pressed again
    Quit             close the program
"""
import sys
import time
import tkinter as tk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from src.choose import FOLDER, Dialog, videos_in
from src.pipeline import Player, Replay, save_heatmaps
from src.recorder import Recorder, find_ffmpeg
from src.screen import SIZE, Screen

RECORDINGS = Path("runs/recordings")


def use_real_pixels():
    """Windows enlarges, and so blurs, the window of a program that does not ask for real pixels."""
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.OleDLL("shcore").SetProcessDpiAwareness(1)
        except (AttributeError, OSError):          # old Windows, or already set
            pass


class Window:
    def __init__(self, analyzer, message=""):
        self.analyzer = analyzer
        self.path = None              # the video that was chosen
        self.player = None            # the thread that plays it now, None = nothing is playing
        self.last = None              # the last Result of a finished run; Replay needs it
        self.summary = ""             # what is written below the video when a run is finished
        self.recorder = None
        self.ffmpeg = find_ffmpeg()
        FOLDER.mkdir(exist_ok=True)
        self.dialog = None            # the open dialog to choose a file
        self.opened = []              # files that were opened from outside the folder videos/

        self.screen = Screen()
        self.screen.message = message
        self.size = None              # of the picture on the screen
        self.changed = True           # something is different, so draw and show everything
        self.new_frame = False        # only the video, the heatmap and the FPS are different

        use_real_pixels()
        self.root = tk.Tk()
        self.root.title("Badminton Heatmap")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        # As large as the screen allows. Two screens side by side count as one, so also look at the height
        height = self.root.winfo_screenheight()
        width = min(self.root.winfo_screenwidth(), height * 16 / 9) * 0.92
        zoom = min(width / SIZE[0], height * 0.85 / SIZE[1])
        self.root.geometry(f"{round(SIZE[0] * zoom)}x{round(SIZE[1] * zoom)}")
        self.root.minsize(round(SIZE[0] * 0.6), round(SIZE[1] * 0.6))

        self.canvas = tk.Canvas(self.root, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.boxes = None             # where the photos lie on the canvas
        self.photos = []              # what the canvas shows: the whole window, then the parts that move
        self.canvas.bind("<Motion>", lambda event: self.point_at(self.screen.at(event.x, event.y)))
        self.canvas.bind("<Leave>", lambda _: self.point_at(None))
        self.canvas.bind("<Button-1>", lambda event: self.click(self.screen.at(event.x, event.y)))

    def run(self):
        self.root.after(10, self.refresh)
        self.root.mainloop()

    # ---------- mouse ----------

    def point_at(self, name):
        if name != self.screen.pointer:
            self.screen.pointer = name
            self.canvas.config(cursor="hand2" if name else "")
            self.changed = True

    def click(self, name):
        was_open, self.screen.open_list = self.screen.open_list, None              # any click closes a list
        if name in ("videos", "views") and name != was_open:
            self.screen.open_list = name
            self.screen.videos = list(self.videos())
        elif isinstance(name, tuple):
            kind, item = name
            if kind == "views":
                self.screen.view = item
            elif item in self.videos():
                self.play(self.videos()[item])
        self.changed = True
        action = {"pause": self.pause, "browse": self.browse, "replay": self.replay, "again": self.run_again,
                  "record": self.record, "quit": self.close}.get(name)
        if action:
            action()

    def buttons(self):
        """(name, text, enabled). Grey while it cannot be used."""
        record = "Record"
        if self.recorder:
            seconds = int(time.perf_counter() - self.recorder.start_time)
            record = f"Stop {seconds // 60}:{seconds % 60:02d}"
        return [("browse", "Browse file...", True), ("replay", "Replay", self.last is not None),
                ("again", "Run again", self.path is not None), ("record", record, True), ("quit", "Quit", True)]

    # ---------- what the buttons do ----------

    def videos(self):
        """Name -> path of everything in the list of videos."""
        return {Path(path).name: path for path in [*videos_in(), *self.opened]}

    def browse(self):
        if self.dialog is None:                    # not a second one
            self.dialog = Dialog(self.root, Path(self.path).resolve().parent if self.path else FOLDER)

    def take_answer(self):
        path = self.dialog.answer()
        if path is not None:                       # None = the dialog is still open
            self.dialog = None
            if path:                               # empty when Cancel was pressed: change nothing
                self.play(path)

    def play(self, path):
        """Run the models on this video, from the first frame."""
        self.path, self.last = path, None
        self.screen.video = Path(path).name
        if str(path) not in map(str, self.videos().values()):
            self.opened.append(path)
        self.start(self.analyzer)

    def run_again(self):
        self.play(self.path)

    def replay(self):
        self.start(Replay(self.analyzer.moments))

    def pause(self):
        """Pause, or go on. Record keeps recording: it shows the window as it is."""
        self.screen.paused = not self.screen.paused
        if self.screen.paused:
            self.player.pause()
            self.say("Paused")
        else:
            self.player.resume()
            self.say(self.doing())

    def record(self):
        if self.recorder:
            self.recorder.close()
            if self.recorder.error:
                self.say(f"The recording failed: {self.recorder.error}")
            else:
                size = self.recorder.path.stat().st_size / 1e6
                self.say(f"Recording saved in {self.recorder.path} ({size:.1f} MB)")
            self.recorder = None
        else:
            path = RECORDINGS / time.strftime("%Y-%m-%d_%H-%M-%S.mp4")
            try:
                self.recorder = Recorder(path, self.picture, time.perf_counter(), self.ffmpeg)
            except OSError as problem:
                self.say(str(problem))

    def close(self):
        if self.dialog:
            self.dialog.close()
        if self.player:
            self.player.stop()        # otherwise the thread keeps running without a window
        if self.recorder:
            self.recorder.close()     # otherwise the video file cannot be opened
        self.root.destroy()

    # ---------- showing ----------

    def start(self, analyzer):
        if self.player:
            self.player.stop()        # wait for it: only one thread at a time may use the models
        self.screen.result = self.screen.fps = None
        self.screen.running, self.screen.paused = True, False
        self.say("Opening the video...")
        self.player = Player(self.path, analyzer)
        self.player.start()

    def doing(self):
        """What to write below the video while it plays."""
        if self.screen.result and self.screen.result.message:
            return self.screen.result.message
        return "Replay of the last run" if isinstance(self.player.analyzer, Replay) else "Detecting the players..."

    def say(self, message):
        self.screen.message = message
        self.changed = True

    def refresh(self):
        """Runs all the time: takes the newest result, and draws only when something is different."""
        if self.dialog:
            self.take_answer()
        if self.player:
            self.take_result(self.player)
        buttons = self.buttons()
        size = self.canvas.winfo_width(), self.canvas.winfo_height()
        everything = self.changed or buttons != self.screen.buttons or size != self.size
        if (everything or self.new_frame) and min(size) > 50:     # 1 x 1 until the window is really open
            self.screen.buttons = buttons
            self.show(size, everything)
        if self.recorder:
            self.recorder.add(self.picture, time.perf_counter())
        self.root.after(5, self.refresh)

    def take_result(self, player):
        finished = player.finished                 # read before `latest`, so the last frame is never missed
        result = player.latest
        if result is not None and result is not self.screen.result:
            before, self.screen.result = self.screen.result, result
            self.screen.fps = result.fps or self.screen.fps            # there is none right after a pause
            if (before is None or before.message != result.message) and not self.screen.paused:
                self.say(self.doing())
            if before is None:
                self.changed = True                # the pause sign can be used now
            self.new_frame = True
        if finished:
            self.player, self.screen.running, self.screen.paused = None, False, False
            self.finish(player)

    def finish(self, player):
        if player.error:
            self.say(player.error)
        elif isinstance(player.analyzer, Replay):
            self.screen.result = self.last         # the end of a replay is always the end of the run
            self.say(self.summary)
        else:
            self.last = player.latest
            if self.last.court_color is None:
                self.summary = "Finished. The court was never found, so there is no heatmap"
            elif not any(table.any() for table in self.last.heatmap.seconds.values()):
                self.summary = f"Finished. {self.last.message or 'No player was found'}"
            else:
                try:
                    self.summary = f"Finished. Heatmaps saved in {save_heatmaps(self.last, self.path)}"
                except OSError as problem:
                    self.summary = f"Finished, but the heatmaps cannot be saved: {problem}"
            self.say(self.summary)

    def show(self, size, everything=True):
        """Draws the window. Giving pixels to tkinter is the slow part, so a new frame only sends what moves."""
        self.changed = self.new_frame = False
        self.picture = self.screen.draw(*size)
        boxes = [(0, 0, *size), *self.screen.moving()]
        everything = everything or boxes != self.boxes
        images = [Image.fromarray(cv2.cvtColor(self.picture[y0:y1, x0:x1], cv2.COLOR_BGR2RGBA))
                  if everything or i > 0 else None for i, (x0, y0, x1, y1) in enumerate(boxes)]
        if boxes == self.boxes:
            for photo, image in zip(self.photos, images):
                if image:
                    photo.paste(image)             # faster than a new PhotoImage
        else:
            self.size, self.boxes = size, boxes    # the window or the view has another size now
            self.canvas.delete("all")
            self.photos = [ImageTk.PhotoImage(image) for image in images]      # tkinter does not keep them
            for photo, box in zip(self.photos, boxes):
                self.canvas.create_image(box[0], box[1], image=photo, anchor="nw")
