"""Measures the trained models the way run.py uses them. Run it whenever a new model arrives.

    python tools/evaluate.py                                      weights/courtnet.pt and weights/footnet.pt
    python tools/evaluate.py --court runs/new/best.pt             another court model
    python tools/evaluate.py --feet runs/new/best.pt --images 40  a quick look at 40 images

Needs the images of data_court.zip in data/court_roboflow/. Uses the validation split. The test split
(--split test) is for one final measurement, after every choice has been made.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.court import CORNERS_M, POINTS_M, SIZE, CourtFinder, project
from src.dataset import court_samples, foot_samples
from src.footnet import FootFinder, position
from src.metrics import court_error, pixel_error
from src.model import load_model


def pick(samples, count):
    """`count` samples spread over the whole list, so that many videos are included."""
    if count and count < len(samples):
        samples = [samples[i] for i in np.linspace(0, len(samples) - 1, count).astype(int)]
    missing = [s.image for s in samples if not s.image.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, for example {missing[0]}\nUnzip data_court.zip first")
    return samples


def true_court(sample, frame):
    """Homography metres -> pixels from the labeled court points."""
    pixels = sample.points * [frame.shape[1], frame.shape[0]]
    return cv2.findHomography(POINTS_M[sample.visible == 1], pixels[sample.visible == 1], 0)[0]


def line(name, values, unit):
    if len(values):
        print(f"  {name:<34} mean {np.mean(values):6.2f} {unit}   median {np.median(values):6.2f}   worst {np.max(values):6.2f}")


def evaluate_court(model, samples):
    finder, pixels, before, after, seconds, missed = CourtFinder(model), [], [], [], [], []
    for s in samples:
        frame = s.read()
        truth = true_court(s, frame)
        pixels.append(pixel_error(model(frame).reshape(20, 2), s.points, s.visible))
        zoom = np.array([frame.shape[1] / SIZE[0], frame.shape[0] / SIZE[1]])
        guess = cv2.getPerspectiveTransform((finder.guess(frame) * zoom).astype(np.float32), CORNERS_M)
        before.append(court_error(guess, truth))
        start = time.perf_counter()
        court = finder.find(frame)
        seconds.append(time.perf_counter() - start)
        if court is None:
            missed.append(f"{s.video} frame {s.frame}")
        else:
            after.append(court_error(court.to_metres, truth))
    print(f"\nCourt, {len(samples)} images")
    line("CourtNet, 512x288 image", pixels, "px")
    line("CourtNet alone", before, "m ")
    line("after fitting to the white lines", after, "m ")
    line("time to find the court", seconds, "s ")
    print(f"  court not found: {len(missed)} {missed[:5] if missed else ''}")


def evaluate_feet(model, samples, court_labels):
    finder, seconds = FootFinder(model), []
    pixels, metres, refused = ({"near": [], "far": []} for _ in range(3))
    for s in samples:
        frame = s.read()
        size = [frame.shape[1], frame.shape[0]]
        to_metres = np.linalg.inv(true_court(court_labels[s.video, s.frame], frame))
        start = time.perf_counter()
        feet = finder.find(frame)
        seconds.append(time.perf_counter() - start)
        for i, side in enumerate(("near", "far")):
            if not s.visible[i].all():
                continue
            pixels[side].append(pixel_error(feet[side] / size, s.points[i]))
            place = project(to_metres, feet[side]).mean(axis=0)
            metres[side].append(np.linalg.norm(place - project(to_metres, s.points[i] * size).mean(axis=0)))
            court = type("LabeledCourt", (), {"to_metres": to_metres})
            refused[side].append(position(feet[side], side, court) is None)
    print(f"\nFeet, {len(samples)} images (position in metres uses the labeled court)")
    for side in ("near", "far"):
        line(f"FootNet {side}, per foot, 512x288", pixels[side], "px")
        line(f"{side} player position", metres[side], "m ")
        print(f"  {side} player refused as impossible: {sum(refused[side])}")
    line("time per frame", np.array(seconds) * 1000, "ms")


def main():
    parser = argparse.ArgumentParser(description="Measure the trained models")
    parser.add_argument("--court", default=ROOT / "weights/courtnet.pt")
    parser.add_argument("--feet", default=ROOT / "weights/footnet.pt")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--images", type=int, default=0, help="use only this many images")
    args = parser.parse_args()
    labels = court_samples(args.split)
    if Path(args.court).exists():
        evaluate_court(load_model(args.court, 40), pick(labels, args.images))
    else:
        print(f"No court model at {args.court}")
    if Path(args.feet).exists():
        by_frame = {(s.video, s.frame): s for s in labels}
        evaluate_feet(load_model(args.feet, 8), pick(foot_samples(args.split), args.images), by_frame)
    else:
        print(f"No foot model at {args.feet}")


if __name__ == "__main__":
    main()
