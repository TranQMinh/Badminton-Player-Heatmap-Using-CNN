"""Opens the program.

    python run.py              open the window, press "Browse file..." to choose a video
    python run.py video.mp4    open the window and play that video at once

Needs weights/courtnet.pt. Without weights/footnet.pt the video plays and the court is found, but the heatmap
stays empty. How it works and which file does what: docs/program.md
"""
import argparse
from pathlib import Path

from src.court import CourtFinder
from src.footnet import FootFinder
from src.model import load_model
from src.pipeline import Analyzer

WEIGHTS = Path(__file__).resolve().parent / "weights"


def main():
    parser = argparse.ArgumentParser(description="Heatmap of badminton players from a video")
    parser.add_argument("video", nargs="?", help="video file; leave it out to choose one in the window")
    args = parser.parse_args()
    if args.video and not Path(args.video).is_file():
        raise SystemExit(f"File not found: {args.video}")

    try:
        court_finder = CourtFinder(load_model(WEIGHTS / "courtnet.pt", num_outputs=40))
    except FileNotFoundError as problem:
        raise SystemExit(str(problem))
    foot_finder, message = None, ""
    if (WEIGHTS / "footnet.pt").exists():
        foot_finder = FootFinder(load_model(WEIGHTS / "footnet.pt", num_outputs=8))
    else:
        message = "No foot model yet (weights/footnet.pt): the court is found, but the heatmap stays empty"

    try:
        from src.window import Window
    except ImportError as problem:
        raise SystemExit(f"{problem}. The window needs Pillow (pip install pillow) and tkinter "
                         "(on Ubuntu: sudo apt install python3-tk)")
    window = Window(Analyzer(court_finder, foot_finder), message)
    if args.video:
        window.play(args.video)
    window.run()


if __name__ == "__main__":
    main()
