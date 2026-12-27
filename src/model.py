"""The CNN classes used by both models, and the function that opens a trained checkpoint.

CourtNet and FootNet are plain CNNs with a different number of outputs:
    CourtNet  40 numbers = 20 court points x (u, v)
    FootNet    8 numbers = [near, far] x [left foot, right foot] x (u, v)

A checkpoint is a dictionary saved by the training notebook:
    model           state_dict
    size            (height, width) of the input image
    y_mean, y_std   used to turn the output back into coordinates from 0 to 1
    config          optional: {"channels": [...], "hidden": 128}. Missing = the baseline below
    architecture    only from the notebooks basic_cnn_aug: the name of the model, for example "19.TwoDense"
    stage           only from 16.ProgressiveTraining: 4 = all 5 conv layers were in use when it was saved

To use a different architecture, add its class here and build it in build_net().
"""
from pathlib import Path

import cv2
import torch
import torch.nn as nn

from src.court import POINTS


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


class BasicCNN(nn.Module):
    """The network of notebooks/*/basic_cnn_aug: 5 conv layers without batch normalization, then dense layers.

    03, 15, 16, 17 and 19 differ only in how they were trained or in their dense layers, so one class runs them all:
    `hidden` is (128,) for 03, 15 and 16, (64,) for 17 and (256, 128) for 19.
    """

    def __init__(self, num_outputs, hidden=(128,)):
        super().__init__()
        channels = (3, 16, 32, 64, 128, 128)
        for i in range(1, 6):
            conv = nn.Conv2d(channels[i - 1], channels[i], kernel_size=3, padding=1)
            setattr(self, f"conv_layer{i}", nn.Sequential(conv, nn.ReLU(), nn.MaxPool2d(2)))
        layers, units = [nn.Flatten()], (128 * 4 * 8, *hidden)        # a 144x256 image leaves the conv layers as 4x8
        for a, b in zip(units, units[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.dense = nn.Sequential(*layers, nn.Linear(units[-1], num_outputs))

    def forward(self, x):
        for i in range(1, 6):
            x = getattr(self, f"conv_layer{i}")(x)
        return self.dense(x)


DENSE_LAYERS = {"03.Conv5": (128,), "15.ShortcutBack": (128,), "16.ProgressiveTraining": (128,),
                "17.Dense64": (64,), "19.TwoDense": (256, 128)}


def build_net(checkpoint, num_outputs):
    """The right network for a checkpoint, with the trained weights loaded."""
    name, weights = checkpoint.get("architecture"), checkpoint["model"]
    if name is None:
        net = BaselineCNN(num_outputs, tuple(checkpoint["size"]), **checkpoint.get("config", {}))
    elif name not in DENSE_LAYERS:
        raise ValueError(f"{name} has no network in src/model.py yet")
    elif checkpoint.get("stage") not in (None, 4):
        raise ValueError(f"This {name} was saved at stage {checkpoint['stage']}, before all 5 conv layers were in use")
    else:
        net = BasicCNN(num_outputs, DENSE_LAYERS[name])
        # Leave out the parts that only help training: branches (15), dense layers of the earlier stages (16)
        weights = {k: v for k, v in weights.items() if k.startswith(("conv_layer", "dense."))}
    net.load_state_dict(weights)
    return net


class Predictor:
    """A trained model that takes a BGR frame of any size and returns coordinates from 0 to 1."""

    def __init__(self, checkpoint, num_outputs, device):
        self.size = tuple(checkpoint["size"])
        self.device = device
        self.net = build_net(checkpoint, num_outputs).to(device).eval()
        self.mean, self.std = checkpoint["y_mean"], checkpoint["y_std"]
        self.order = None
        if num_outputs == 2 * len(POINTS) and "architecture" in checkpoint:
            # The notebooks basic_cnn_aug sort the court points by name (x1y1, x1y2, ...), src/court.py goes row by row
            by_name = sorted(POINTS)
            self.order = [by_name.index(point) for point in POINTS]

    @torch.no_grad()
    def __call__(self, frame):
        height, width = self.size
        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)          # OpenCV reads BGR, training used RGB
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255
        out = (self.net(x)[0].cpu() * self.std + self.mean).numpy()
        return out if self.order is None else out.reshape(-1, 2)[self.order].reshape(-1)


def load_model(path, num_outputs):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}: put it in {path.parent}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # weights_only=True: a checkpoint can hold numbers only, never code
    return Predictor(torch.load(path, map_location="cpu", weights_only=True), num_outputs, device)
