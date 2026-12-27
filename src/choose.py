"""The two ways to choose a video: the folder videos/ and the dialog to choose any file."""
import shutil
import subprocess
from pathlib import Path
from tkinter import filedialog, font

FOLDER = Path(__file__).resolve().parent.parent / "videos"
TYPES = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm")


def videos_in(folder=FOLDER):
    """Paths of the videos in this folder, by name."""
    if not folder.is_dir():
        return []
    return sorted((path for path in folder.iterdir() if f"*{path.suffix.lower()}" in TYPES),
                  key=lambda path: path.name.lower())


class Dialog:
    """Asks for a video. Call answer() until it is not None: a path, or "" when Cancel was pressed.

    The dialog of tkinter is small and hard to read on Linux, so there zenity is used, the dialog of the
    Ubuntu desktop. It is a separate program, so the video in the window keeps playing.
    """

    def __init__(self, root, folder):
        self.root, self.folder, self.process = root, folder, None
        zenity = shutil.which("zenity") if root.tk.call("tk", "windowingsystem") == "x11" else None
        if zenity:
            types = " ".join(TYPES) + " " + " ".join(TYPES).upper()
            self.process = subprocess.Popen(
                [zenity, "--file-selection", "--title=Choose a video", f"--filename={folder}/",
                 f"--file-filter=Videos | {types}", "--file-filter=All files | *"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def answer(self):
        if self.process is None:
            return self.ask_tkinter()
        if self.process.poll() is None:
            return None                              # still open
        path = self.process.stdout.read().decode().rstrip("\n")
        if self.process.returncode in (0, 1):        # 1 = Cancel
            return path
        return self.ask_tkinter()                    # zenity does not work here

    def ask_tkinter(self):
        if self.root.tk.call("tk", "windowingsystem") == "x11":
            for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkIconFont", "TkHeadingFont"):
                font.nametofont(name, self.root).configure(size=-max(14, self.root.winfo_screenheight() // 75))
        kinds = [("Videos", " ".join(TYPES)), ("All files", "*.*")]
        return filedialog.askopenfilename(parent=self.root, title="Choose a video", initialdir=self.folder,
                                          filetypes=kinds) or ""

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
