"""The CNN class used by both models, and the function that opens a trained checkpoint.

CourtNet and FootNet are the same plain CNN with a different number of outputs:
    CourtNet  40 numbers = 20 court points x (u, v)
    FootNet    8 numbers = [near, far] x [left foot, right foot] x (u, v)

A checkpoint is a dictionary saved by the training notebook:
    model           state_dict
    size            (height, width) of the input image
    y_mean, y_std   used to turn the output back into coordinates from 0 to 1
    config          optional: {"channels": [...], "hidden": 128}. Missing = the baseline below

To use a different architecture, add its class here and build it in load_model().
"""
from pathlib import Path

import cv2
import torch
import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    def __init__(self, num_outputs, size=(288, 512), channels=(16, 32, 64, 128, 128), hidden=128):
        super().__init__()
        sizes = [3, *channels]
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(sizes, sizes[1:])])
        shrink = 2 ** len(channels)               # every block halves the height and the width
        flat = channels[-1] * (size[0] // shrink) * (size[1] // shrink)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, hidden), nn.ReLU(), nn.Linear(hidden, num_outputs))

    def forward(self, x):
        return self.head(self.features(x))


class Predictor:
    """A trained model that takes a BGR frame of any size and returns coordinates from 0 to 1."""

    def __init__(self, checkpoint, num_outputs, device):
        self.size = tuple(checkpoint["size"])
        self.device = device
        self.net = BaselineCNN(num_outputs, self.size, **checkpoint.get("config", {}))
        self.net.load_state_dict(checkpoint["model"])
        self.net.to(device).eval()
        self.mean, self.std = checkpoint["y_mean"], checkpoint["y_std"]

    @torch.no_grad()
    def __call__(self, frame):
        height, width = self.size
        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)          # OpenCV reads BGR, training used RGB
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255
        return (self.net(x)[0].cpu() * self.std + self.mean).numpy()


def load_model(path, num_outputs):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}: put it in {path.parent}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # weights_only=True: a checkpoint can hold numbers only, never code
    return Predictor(torch.load(path, map_location="cpu", weights_only=True), num_outputs, device)
