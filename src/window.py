"""The program window. It only shows things: no model and no calculation here.

Left: the video (a "Browse file..." button when there is none). Middle: an arrow and the FPS.
Right: the heatmap, with a list to choose "Our side", "Opponent" or "Both".
"""
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np

from src.court import LENGTH, NET, WIDTH
from src.heatmap import AREA, VIEWS, court_xy, draw, draw_dot
from src.pipeline import Player, save_heatmaps

VIDEO = (800, 450)                        # 16:9
RIGHT = (430, 600)                        # room for the heatmap and its labels
LABELS = 70                               # room on the left of the heatmap for the y labels
FONT = ("TkDefaultFont", 13)
SMALL = ("TkDefaultFont", 9)
VIDEO_TYPES = [("Video", "*.mp4 *.avi *.mov *.mkv *.webm *.MP4 *.AVI *.MOV"), ("All files", "*.*")]


def to_photo(image):
    """BGR image -> something tkinter can show."""
    return tk.PhotoImage(data=cv2.imencode(".ppm", image)[1].tobytes(), format="ppm")


def fit_frame(frame, dots=None):
    """Resize the frame into the video box. Another shape than 16:9 gets white borders, never stretched."""
    height, width = frame.shape[:2]
    zoom = min(VIDEO[0] / width, VIDEO[1] / height)
    w, h = round(width * zoom), round(height * zoom)
    left, top = (VIDEO[0] - w) // 2, (VIDEO[1] - h) // 2
    box = np.full((VIDEO[1], VIDEO[0], 3), 255, np.uint8)
    box[top:top + h, left:left + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    for x, y in (dots or {}).values():
        draw_dot(box, (round(x * zoom) + left, round(y * zoom) + top), radius=5)
    return box


class Window:
    def __init__(self, analyzer, message=""):
        self.analyzer = analyzer
        self.player = None
        self.shown = None             # the Result on screen
        self.saved = False

        self.root = tk.Tk()
        self.root.title("Badminton Heatmap")
        self.root.configure(bg="white")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        left = tk.Frame(self.root, bg="white")
        middle = tk.Frame(self.root, bg="white")
        right = tk.Frame(self.root, bg="white")
        left.grid(row=0, column=0, padx=(30, 10), pady=(20, 0))
        middle.grid(row=0, column=1)
        right.grid(row=0, column=2, padx=(0, 20), pady=(20, 0))

        tk.Label(left, text="Video", font=FONT, bg="white").pack(pady=4)
        self.video = tk.Canvas(left, width=VIDEO[0], height=VIDEO[1], bg="white",
                               highlightthickness=1, highlightbackground="black")
        self.video.pack()
        self.browse_big = tk.Button(self.video, text="Browse file...", font=FONT, command=self.browse)
        self.browse_small = tk.Button(left, text="Browse file...", command=self.browse)

        self.arrow = tk.Canvas(middle, width=110, height=70, bg="white", highlightthickness=0)
        self.arrow.pack()
        self.arrow_shape = self.arrow.create_polygon(5, 20, 70, 20, 70, 3, 105, 35, 70, 67, 70, 50, 5, 50,
                                                     fill="#cccccc", outline="black")
        self.fps = tk.Label(middle, text="FPS: --", font=FONT, bg="white", width=9)
        self.fps.pack()

        tk.Label(right, text="Heatmap", font=FONT, bg="white").pack(pady=4)
        self.view = ttk.Combobox(right, values=list(VIEWS), state="readonly", width=14, font=FONT)
        self.view.bind("<<ComboboxSelected>>", lambda _: self.show_heatmap())
        self.view.pack()
        self.map = tk.Canvas(right, width=RIGHT[0], height=RIGHT[1], bg="white", highlightthickness=0)
        self.map.pack()

        self.status = tk.Label(self.root, text=message, font=SMALL, bg="white", fg="#444444")
        self.status.grid(row=1, column=0, columnspan=3, pady=(0, 10))

        # Fix the window at the size of its tallest view, so it does not jump when the view changes
        self.view.set("Both")
        self.show_empty()
        self.root.update_idletasks()
        self.root.geometry(f"{self.root.winfo_reqwidth()}x{self.root.winfo_reqheight()}")
        self.root.rowconfigure(0, weight=1)
        self.view.set("Our side")
        self.show_heatmap()

    # ---------- starting and stopping ----------

    def browse(self):
        path = filedialog.askopenfilename(title="Choose a video", filetypes=VIDEO_TYPES)
        if path:                      # empty when Cancel was pressed: change nothing
            self.play(path)

    def play(self, path):
        if self.player:
            self.player.stop()
        self.shown, self.saved = None, False
        self.show_empty(browse=False)
        self.status.config(text="Opening the video...")
        self.player = Player(path, self.analyzer)
        self.player.start()

    def close(self):
        if self.player:
            self.player.stop()        # otherwise the thread keeps running without a window
        self.root.destroy()

    def run(self):
        self.root.after(15, self.refresh)
        self.root.mainloop()

    # ---------- drawing ----------

    def refresh(self):
        """Runs about 60 times per second: shows the newest result, if there is a new one."""
        player = self.player
        if player:
            finished = player.finished            # read before `latest`, so the last frame is never missed
            if player.latest is not None and player.latest is not self.shown:
                self.shown = player.latest
                self.show_video()
                self.show_heatmap()
                self.status.config(text=self.shown.message)
                if self.shown.fps:
                    self.fps.config(text=f"FPS: {self.shown.fps:.0f}")
            if finished and not self.saved:
                self.saved = True
                self.finish(player)
        self.root.after(15, self.refresh)

    def finish(self, player):
        self.arrow.itemconfig(self.arrow_shape, fill="#cccccc")
        if player.error:
            self.status.config(text=player.error)
            if self.shown is None:
                self.show_empty()
        elif self.shown.court_color is None:
            self.status.config(text="Finished. The court was never found, so there is no heatmap")
        elif not any(table.any() for table in self.shown.heatmap.seconds.values()):
            self.status.config(text=f"Finished. {self.shown.message}")
        else:
            folder = save_heatmaps(self.shown, player.path)
            self.status.config(text=f"Finished. Heatmaps saved in {folder}")

    def show_empty(self, browse=True):
        self.video.delete("all")
        if browse:
            self.video.create_window(VIDEO[0] // 2, VIDEO[1] // 2, window=self.browse_big)
            self.browse_small.pack_forget()
        else:
            self.browse_small.pack(pady=8)       # to choose another video while one is playing
        self.arrow.itemconfig(self.arrow_shape, fill="#cccccc" if browse else "#4472c4")
        self.fps.config(text="FPS: --")
        self.show_heatmap()

    def show_video(self):
        self.video_photo = to_photo(fit_frame(self.shown.frame, self.shown.dots))    # tkinter needs us to keep it
        self.video.delete("all")
        self.video.create_image(1, 1, image=self.video_photo, anchor="nw")

    def show_heatmap(self):
        view = self.view.get()
        x0, x1, y0, y1 = AREA[view]
        scale = min((RIGHT[0] - LABELS - 10) / (x1 - x0), (RIGHT[1] - 50) / (y1 - y0))
        if self.shown is None:
            image = draw(None, view, scale)
        else:
            image = draw(self.shown.heatmap, view, scale, self.shown.court_color, self.shown.players)
        height, width = image.shape[:2]
        left, top = LABELS, 15
        self.map_photo = to_photo(image)
        self.map.delete("all")
        self.map.config(height=height + 50)
        self.map.create_image(left, top, image=self.map_photo, anchor="nw")
        self.map.create_rectangle(left, top, left + width, top + height, outline="black")
        for metres, text in [(0, "0"), (WIDTH / 2, "3.05"), (WIDTH, "6.1 m")]:
            x = left + court_xy((metres, 0), view, scale)[0]
            self.map.create_line(x, top + height, x, top + height + 5)
            self.map.create_text(x, top + height + 14, text=text, font=SMALL)
        for metres, text in [(0, "0"), (NET, "6.7 (net)"), (LENGTH, "13.4 m")]:
            if y0 <= metres <= y1:
                y = top + court_xy((0, metres), view, scale)[1]
                self.map.create_line(left - 5, y, left, y)
                self.map.create_text(left - 8, y, text=text, font=SMALL, anchor="e")
