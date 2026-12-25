"""Test that tools/check_data.py and tools/merge_labels.py catch the right errors. Run: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import merge_labels
import check_data

X, Y = [0, 10, 50, 90, 100], [10, 20, 40, 60, 80, 90]
SPLITS = "video,split\na,train\nb,test\n"
IMAGES = "video,frame,image,width,height,note\na,1,raw/a_1.jpg,200,100,\nb,1,raw/b_1.jpg,200,100,\n"


def court(video="a", image="", flip=False):
    rows = []
    for p in check_data.POINTS:
        u = X[int(p[1]) - 1]
        rows.append(f"{image}{video},1,{p},{200 - u if flip else u},{Y[int(p[3]) - 1]},1\n")
    return "".join(rows)


FEET = "video,frame,side,u1,v1,visible1,u2,v2,visible2,airborne,source\n"


def feet(video="a", near="50,80,1,60,82,1,0,manual", far="50,20,1,55,19,1,0,manual"):
    return f"{video},1,near,{near}\n{video},1,far,{far}\n"


class Case(unittest.TestCase):
    def check(self, **files):
        """Returns (errors, warnings) after replacing a few files in a correct data set."""
        good = {"splits": SPLITS, "court_images": IMAGES,
                "court_points": "video,frame,point,u,v,visible\n" + court(),
                "labels": FEET + feet()}
        with tempfile.TemporaryDirectory() as d:
            for name, text in {**good, **files}.items():
                Path(d, name + ".csv").write_bytes(text if isinstance(text, bytes) else text.encode())
            rep = check_data.Report()
            check_data.check_data(Path(d), rep)
        return "\n".join(rep.errors), "\n".join(rep.warnings)

    def test_good(self):
        self.assertEqual(self.check(), ("", ""))

    def test_broken_files(self):
        head = FEET
        for text, message in [
            ((head + feet()).replace(",", ";"), "separated by ;"),
            ("\ufeff" + head + feet(), "BOM"),
            (head + feet(near="50,5,80,1,60,82,1,0,manual"), "must use a point"),
            (head + "<<<<<<< HEAD\n" + feet(), "conflict"),
            ("vidéo".encode("cp1252"), "UTF-8"),
            ("", "empty file"),
            ("video,frame,side,u,v,visible,airborne,source\na,1,near,50,80,1,0,manual\n", "old format"),
        ]:
            with self.subTest(message):
                self.assertIn(message, self.check(labels=text)[0])

    def test_labels(self):
        for near in ("50,80,1,,,0,0,manual", ",,0,,,0,0,manual"):
            self.assertEqual(self.check(labels=FEET + feet(near=near)), ("", ""))
        for rows, message in [
            (feet(near="50,80,1,60,300,1,0,manual"), "outside the image"),
            (feet(near="50,80,1,,,1,0,manual"), "not numbers"),
            (feet(near="50,80,1,60,82,0,0,manual"), "requires empty"),
            (feet(near="60,82,1,50,80,1,0,manual"), "u1 is larger than u2"),
            (feet(near=",,0,60,82,1,0,manual"), "write it to u1, v1"),
            (feet(near="50,10,1,60,12,1,0,manual"), "higher in the image than the far player"),
            (feet() + feet(), "has 2 rows"),
            ("a,1,near,50,80,1,60,82,1,0,manual\n", "exactly 2 rows"),
            (feet("c"), "is not in splits.csv"),
        ]:
            with self.subTest(message):
                self.assertIn(message, self.check(labels=FEET + rows)[0])
        self.assertIn("machine labels", self.check(labels=FEET + feet("b", near="50,80,1,60,82,1,0,auto"))[1])

    def test_splits(self):
        self.assertIn("has 2 rows", self.check(splits=SPLITS + "a,val\n")[0])
        self.assertIn("is in both", self.check(splits=SPLITS + "t1_c01,train\nt1_c02,test\n")[0])
        self.assertIn("upper and lower case", self.check(splits=SPLITS + "A,train\n")[0])

    def test_aug(self):
        head = "image,video,frame,point,u,v,visible\n"
        self.assertEqual(self.check(court_points_aug=head + court(image="aug/court/a_1_lighter.jpg,")), ("", ""))
        self.assertIn("rename x1", self.check(court_points_aug=head + court(image="aug/court/a_1_flip.jpg,", flip=True))[0])
        self.assertIn("is not in train", self.check(court_points_aug=head + court("b", "aug/court/b_1_lighter.jpg,"))[0])
        flipped = lambda near, far: "image," + FEET + "".join("aug/foot/a_1_flip.jpg," + r + "\n" for r in feet(near=near, far=far).splitlines())
        self.assertEqual(self.check(labels_aug=flipped("140,82,1,150,80,1,0,manual", "145,19,1,150,20,1,0,manual")), ("", ""))
        self.assertIn("swap the two feet", self.check(labels_aug=flipped("150,80,1,140,82,1,0,manual", "145,19,1,150,20,1,0,manual"))[0])
        self.assertIn("plain letters", self.check(court_points_aug=head + court(image="aug/court/café 1.jpg,"))[0])

    def test_banned_and_secret(self):
        for text in ("from ultralytics import YOLO", "resnet34(pretrained=True)", 'Unet(encoder_weights="imagenet")', "ResNet18_Weights.DEFAULT"):
            self.assertTrue(check_data.BANNED.search(text), text)
        for text in ("# YOLO is not used", "resnet34(weights=None)", "pretrained=False"):
            self.assertFalse(check_data.BANNED.search(text), text)
        self.assertTrue(check_data.SECRET.search('Roboflow(api_key="abcDEF123456789")'))
        self.assertFalse(check_data.SECRET.search('Roboflow(api_key="API_KEY")'))

    def test_merge(self):
        row = lambda side, u: {"video": "a", "frame": "1", "side": side, "u": u}
        base = {"n": row("near", "50"), "f": row("far", "20")}
        yen, nhu = {"n": row("near", "55"), "f": row("far", "20.0")}, {"n": row("near", "50"), "f": row("far", "25")}
        new, stats, clash = merge_labels.merge(base, {"yen": yen, "nhu": nhu})
        self.assertEqual([new["n"]["u"], new["f"]["u"], clash], ["55", "25", []])
        self.assertEqual(stats["yen"], (1, 0, 0))
        self.assertEqual(len(merge_labels.merge(base, {"yen": yen, "nhu": {**nhu, "n": row("near", "60")}})[2]), 1)
        part = {"yen": {"n": yen["n"]}}
        self.assertEqual(set(merge_labels.merge(base, part)[0]), {"n", "f"})
        self.assertEqual(set(merge_labels.merge(base, part, delete=True)[0]), {"n"})

    def test_gap(self):
        row = lambda *p: ("name", dict(zip(["side", "u1", "v1", "u2", "v2"], ["near", *p])))
        self.assertIn("5.0 px", merge_labels.gap([row("50", "80", "60", "82"), row("53", "84", "60", "82")]))
        self.assertIn("1.0 px", merge_labels.gap([row("50", "80", "51", "40"), row("50", "40", "51", "80")]))
        self.assertEqual(merge_labels.gap([row("50", "80", "", ""), row("53", "84", "60", "82")]), "")


if __name__ == "__main__":
    unittest.main()
