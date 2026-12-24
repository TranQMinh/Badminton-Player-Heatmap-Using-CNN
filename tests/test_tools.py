"""Kiểm tra tools/kiem_tra.py và tools/gop_nhan.py bắt đúng lỗi. Chạy: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gop_nhan
import kiem_tra

X, Y = [0, 10, 50, 90, 100], [10, 20, 40, 60, 80, 90]
SPLITS = "video,split\na,train\nb,test\n"
IMAGES = "video,frame,image,width,height,note\na,1,raw/a_1.jpg,200,100,\nb,1,raw/b_1.jpg,200,100,\n"


def court(video="a", image="", flip=False):
    rows = []
    for p in kiem_tra.POINTS:
        u = X[int(p[1]) - 1]
        rows.append(f"{image}{video},1,{p},{200 - u if flip else u},{Y[int(p[3]) - 1]},1\n")
    return "".join(rows)


FEET = "video,frame,side,u1,v1,visible1,u2,v2,visible2,airborne,source\n"


def feet(video="a", near="50,80,1,60,82,1,0,manual", far="50,20,1,55,19,1,0,manual"):
    return f"{video},1,near,{near}\n{video},1,far,{far}\n"


class Case(unittest.TestCase):
    def check(self, **files):
        """Trả về (lỗi, cảnh báo) khi thay một vài file trong bộ data đúng."""
        good = {"splits": SPLITS, "court_images": IMAGES,
                "court_points": "video,frame,point,u,v,visible\n" + court(),
                "labels": FEET + feet()}
        with tempfile.TemporaryDirectory() as d:
            for name, text in {**good, **files}.items():
                Path(d, name + ".csv").write_bytes(text if isinstance(text, bytes) else text.encode())
            rep = kiem_tra.Report()
            kiem_tra.check_data(Path(d), rep)
        return "\n".join(rep.errors), "\n".join(rep.warnings)

    def test_good(self):
        self.assertEqual(self.check(), ("", ""))

    def test_broken_files(self):
        head = FEET
        for text, message in [
            ((head + feet()).replace(",", ";"), "ngăn bằng ;"),
            ("\ufeff" + head + feet(), "BOM"),
            (head + feet(near="50,5,80,1,60,82,1,0,manual"), "dấu chấm"),
            (head + "<<<<<<< HEAD\n" + feet(), "conflict"),
            ("vidéo".encode("cp1252"), "UTF-8"),
            ("", "rỗng"),
            ("video,frame,side,u,v,visible,airborne,source\na,1,near,50,80,1,0,manual\n", "dạng cũ"),
        ]:
            with self.subTest(message):
                self.assertIn(message, self.check(labels=text)[0])

    def test_labels(self):
        for near in ("50,80,1,,,0,0,manual", ",,0,,,0,0,manual"):
            self.assertEqual(self.check(labels=FEET + feet(near=near)), ("", ""))
        for rows, message in [
            (feet(near="50,80,1,60,300,1,0,manual"), "ngoài ảnh"),
            (feet(near="50,80,1,,,1,0,manual"), "không phải số"),
            (feet(near="50,80,1,60,82,0,0,manual"), "để trống"),
            (feet(near="60,82,1,50,80,1,0,manual"), "u1 lớn hơn u2"),
            (feet(near=",,0,60,82,1,0,manual"), "ghi vào u1, v1"),
            (feet(near="50,10,1,60,12,1,0,manual"), "cao hơn người far"),
            (feet() + feet(), "có 2 dòng"),
            ("a,1,near,50,80,1,60,82,1,0,manual\n", "đúng 2 dòng"),
            (feet("c"), "chưa có trong splits.csv"),
        ]:
            with self.subTest(message):
                self.assertIn(message, self.check(labels=FEET + rows)[0])
        self.assertIn("nhãn máy", self.check(labels=FEET + feet("b", near="50,80,1,60,82,1,0,auto"))[0])

    def test_splits(self):
        self.assertIn("có 2 dòng", self.check(splits=SPLITS + "a,val\n")[0])
        self.assertIn("nằm ở cả", self.check(splits=SPLITS + "t1_c01,train\nt1_c02,test\n")[0])
        self.assertIn("chữ hoa", self.check(splits=SPLITS + "A,train\n")[0])

    def test_aug(self):
        head = "image,video,frame,point,u,v,visible\n"
        self.assertEqual(self.check(court_points_aug=head + court(image="aug/court/a_1_sang.jpg,")), ("", ""))
        self.assertIn("đổi tên x1", self.check(court_points_aug=head + court(image="aug/court/a_1_lat.jpg,", flip=True))[0])
        self.assertIn("không thuộc train", self.check(court_points_aug=head + court("b", "aug/court/b_1_sang.jpg,"))[0])
        lat = lambda near, far: "image," + FEET + "".join("aug/foot/a_1_lat.jpg," + r + "\n" for r in feet(near=near, far=far).splitlines())
        self.assertEqual(self.check(labels_aug=lat("140,82,1,150,80,1,0,manual", "145,19,1,150,20,1,0,manual")), ("", ""))
        self.assertIn("đổi chỗ hai chân", self.check(labels_aug=lat("150,80,1,140,82,1,0,manual", "145,19,1,150,20,1,0,manual"))[0])
        self.assertIn("không dấu", self.check(court_points_aug=head + court(image="aug/court/sáng 1.jpg,"))[0])

    def test_banned_and_secret(self):
        for text in ("from ultralytics import YOLO", "resnet34(pretrained=True)", 'Unet(encoder_weights="imagenet")', "ResNet18_Weights.DEFAULT"):
            self.assertTrue(kiem_tra.BANNED.search(text), text)
        for text in ("# không dùng YOLO", "resnet34(weights=None)", "pretrained=False"):
            self.assertFalse(kiem_tra.BANNED.search(text), text)
        self.assertTrue(kiem_tra.SECRET.search('Roboflow(api_key="abcDEF123456789")'))
        self.assertFalse(kiem_tra.SECRET.search('Roboflow(api_key="API_KEY")'))

    def test_merge(self):
        row = lambda side, u: {"video": "a", "frame": "1", "side": side, "u": u}
        base = {"n": row("near", "50"), "f": row("far", "20")}
        yen, nhu = {"n": row("near", "55"), "f": row("far", "20.0")}, {"n": row("near", "50"), "f": row("far", "25")}
        new, stats, clash = gop_nhan.merge(base, {"yen": yen, "nhu": nhu})
        self.assertEqual([new["n"]["u"], new["f"]["u"], clash], ["55", "25", []])
        self.assertEqual(stats["yen"], (1, 0, 0))
        self.assertEqual(len(gop_nhan.merge(base, {"yen": yen, "nhu": {**nhu, "n": row("near", "60")}})[2]), 1)
        part = {"yen": {"n": yen["n"]}}
        self.assertEqual(set(gop_nhan.merge(base, part)[0]), {"n", "f"})
        self.assertEqual(set(gop_nhan.merge(base, part, delete=True)[0]), {"n"})

    def test_gap(self):
        row = lambda *p: ("ten", dict(zip(["side", "u1", "v1", "u2", "v2"], ["near", *p])))
        self.assertIn("5.0 px", gop_nhan.gap([row("50", "80", "60", "82"), row("53", "84", "60", "82")]))
        self.assertIn("1.0 px", gop_nhan.gap([row("50", "80", "51", "40"), row("50", "40", "51", "80")]))
        self.assertEqual(gop_nhan.gap([row("50", "80", "", ""), row("53", "84", "60", "82")]), "")


if __name__ == "__main__":
    unittest.main()
