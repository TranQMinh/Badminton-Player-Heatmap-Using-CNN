"""Checks that src/model.py runs the models of the notebooks basic_cnn_aug exactly as they were trained.

Run from the repo root: python -m unittest discover tests
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import model
from src.court import POINTS


def notebook_classes(kind):
    """The model classes, taken from the code cells of the notebook itself."""
    path = ROOT / f"notebooks/{kind}/basic_cnn_aug/{kind}_basic_cnn_aug.ipynb"
    names = {"nn": nn, "torch": torch}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "(nn.Module)" in source or "(Conv5)" in source:
            exec(source, names)
    return names


def checkpoint(net, name, outputs, stage=None):
    return {"model": net.state_dict(), "architecture": name, "stage": stage, "size": (144, 256),
            "y_mean": torch.zeros(outputs), "y_std": torch.ones(outputs)}


class SameAsNotebook(unittest.TestCase):
    def compare(self, kind, outputs, models):
        classes, x = notebook_classes(kind), torch.rand(2, 3, 144, 256)
        for name, class_name in models.items():
            with self.subTest(name), torch.no_grad():
                trained = classes[class_name]().eval()
                net = model.build_net(checkpoint(trained, name, outputs, getattr(trained, "stage", None)), outputs).eval()
                np.testing.assert_allclose(net(x), trained(x), atol=1e-6)

    def test_foot(self):
        self.compare("foot", 8, {"03.Conv5": "Conv5", "15.ShortcutBack": "ShortcutBack",
                                 "17.Dense64": "Dense64", "19.TwoDense": "TwoDense"})

    def test_court(self):
        self.compare("court", 40, {"03.Conv5": "Conv5", "16.ProgressiveTraining": "ProgressiveTraining"})


class PointOrder(unittest.TestCase):
    def test_court_points_are_in_the_order_of_the_program(self):
        """A network that always answers k for the k-th point of the notebook (points sorted by name)."""
        net = model.BasicCNN(40)
        saved = checkpoint(net, "03.Conv5", 40)
        for weight in saved["model"].values():
            weight.zero_()
        saved["y_mean"] = torch.arange(20.).repeat_interleave(2)
        answer = model.Predictor(saved, 40, "cpu")(np.zeros((720, 1280, 3), np.uint8)).reshape(20, 2)
        by_name = sorted(POINTS)
        self.assertEqual([by_name[int(u)] for u, _ in answer], list(POINTS))


class Refused(unittest.TestCase):
    def test_unfinished_progressive_training(self):
        with self.assertRaises(ValueError):
            model.build_net(checkpoint(model.BasicCNN(40), "16.ProgressiveTraining", 40, stage=2), 40)

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            model.build_net(checkpoint(model.BasicCNN(40), "99.Unknown", 40), 40)


if __name__ == "__main__":
    unittest.main()
