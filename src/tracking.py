"""Smooths the position of one player over time. Uses past frames only, never future ones.

Not handled: jumps. While both feet are in the air, the homography puts the player too far from the camera.
FootNet does not say whether a player is in the air, so only sudden large moves are dropped.
"""
import numpy as np


class Tracker:
    SMOOTH = 0.15       # seconds; larger = smoother but later
    MAX_SPEED = 7.0     # metres per second, faster than a player moves on court
    NOISE = 1.0         # metres of model error allowed on top of the speed limit
    HOLD = 0.5          # seconds the last position is kept when there is no new one

    def __init__(self):
        self.position = None
        self.seen_at = None       # time of the last accepted measurement
        self.time = None          # time of the last update

    def update(self, time, measured):
        """Returns the smoothed position, or None when the player has been lost for too long."""
        step = 0 if self.time is None else time - self.time
        self.time = time
        if self.position is not None and time - self.seen_at > self.HOLD:
            self.position = None                                # lost: start again at the next measurement
        if measured is not None:
            if self.position is None:
                self.position, self.seen_at = np.array(measured, float), time
            elif np.linalg.norm(measured - self.position) <= self.NOISE + self.MAX_SPEED * (time - self.seen_at):
                self.position = self.position + (1 - np.exp(-step / self.SMOOTH)) * (measured - self.position)
                self.seen_at = time
        return self.position
