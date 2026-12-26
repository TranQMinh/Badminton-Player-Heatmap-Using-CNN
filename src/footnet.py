"""Finds both feet of each player in a frame.

FootNet gives 8 numbers: [near, far] x [left foot, right foot in the image] x (u, v), from 0 to 1.
Position of a player: each foot is converted to metres first, then the midpoint is taken.
The midpoint is not taken in pixels, because a pixel is worth more metres on the far side.
"""
import numpy as np

from src.court import LENGTH, NET, WIDTH, project

OUTSIDE = 1.5     # metres a player may stand outside the lines
ACROSS = 0.5      # metres a foot may be on the wrong side of the net (reaching over, model error)


class FootFinder:
    def __init__(self, model):
        self.model = model

    def find(self, frame):
        """{"near": 2x2 array of pixels, "far": ...}: row 0 = left foot, row 1 = right foot."""
        height, width = frame.shape[:2]
        near, far = self.model(frame).reshape(2, 2, 2) * [width, height]
        return {"near": near, "far": far}


def position(feet, side, court):
    """Midpoint of the two feet in metres, or None when it cannot be that player."""
    x, y = project(court.to_metres, feet).mean(axis=0)
    first, last = (NET - ACROSS, LENGTH + OUTSIDE) if side == "near" else (-OUTSIDE, NET + ACROSS)
    if not (-OUTSIDE <= x <= WIDTH + OUTSIDE and first <= y <= last):
        return None
    return np.array([x, y])
