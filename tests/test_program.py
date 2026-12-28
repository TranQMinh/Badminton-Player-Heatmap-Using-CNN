"""Test src/. No images, trained weights or window needed. Run: python -m unittest discover tests"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import cv2
    import numpy as np
    import torch
    from src import choose, court, footnet, heatmap, metrics, model, pipeline, recorder, screen, tracking
except ImportError:
    cv2 = None

HEIGHT, WIDTH = 720, 1280


def fake_court(shift=(0, 0)):
    """A drawn green court seen from behind, and the homography metres -> pixels that made it."""
    corners = np.float32([[470, 250], [810, 250], [1080, 660], [200, 660]]) + np.float32(shift)
    to_pixels = cv2.getPerspectiveTransform(court.CORNERS_M, corners)
    image = np.full((HEIGHT, WIDTH, 3), (90, 140, 80), np.uint8)
    for a, b in court.LINES:
        a, b = np.rint(court.project(to_pixels, [a, b]) * 16).astype(int).tolist()    # shift=4: 1/16 pixel
        cv2.line(image, a, b, (240, 240, 240), 4, cv2.LINE_AA, shift=4)
    return image, to_pixels


def court_model(to_pixels, error=(0, 0)):
    """Stands in for CourtNet: the right points, moved by `error` pixels."""
    points = (court.project(to_pixels, court.POINTS_M) + error) / [WIDTH, HEIGHT]
    return lambda frame: points.ravel()


def foot_model(to_pixels, near, far):
    """Stands in for FootNet: feet 40 cm apart around the given positions in metres."""
    feet = [[(x - 0.2, y), (x + 0.2, y)] for x, y in (near, far)]
    out = np.array([court.project(to_pixels, pair) for pair in feet]) / [WIDTH, HEIGHT]
    return lambda frame: out.ravel()


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Court(unittest.TestCase):
    def setUp(self):
        self.image, self.to_pixels = fake_court()

    def test_fitting_corrects_the_model(self):
        finder = court.CourtFinder(court_model(self.to_pixels, error=(12, -15)))
        found = finder.find(self.image)
        self.assertLess(metrics.court_error(found.to_metres, self.to_pixels), 0.05)
        np.testing.assert_allclose(found.color, (90, 140, 80), atol=3)

    def test_guess_on_the_wrong_parallel_line(self):
        # The far and left sides of the guess lie on the next line inside the court
        inside = court.project(self.to_pixels, [[0.46, 0.76], [6.10, 0.76], [6.10, 13.40], [0.46, 13.40]])
        to_guess = cv2.getPerspectiveTransform(court.CORNERS_M, inside.astype(np.float32))
        found = court.CourtFinder(court_model(to_guess)).find(self.image)
        self.assertLess(metrics.court_error(found.to_metres, self.to_pixels), 0.05)

    def test_no_court(self):
        finder = court.CourtFinder(court_model(self.to_pixels))
        self.assertIsNone(finder.find(np.full_like(self.image, 90)))

    def test_moved_camera_is_noticed(self):
        finder = court.CourtFinder(court_model(self.to_pixels))
        found = finder.find(self.image)
        self.assertTrue(finder.still_there(self.image, found))
        self.assertFalse(finder.still_there(fake_court(shift=(25, 10))[0], found))


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Feet(unittest.TestCase):
    def setUp(self):
        self.image, self.to_pixels = fake_court()
        self.court = court.CourtFinder(court_model(self.to_pixels)).find(self.image)

    def place(self, side, near=(2, 10), far=(4, 3)):
        feet = footnet.FootFinder(foot_model(self.to_pixels, near, far)).find(self.image)
        return footnet.position(feet[side], side, self.court)

    def test_position_in_metres(self):
        np.testing.assert_allclose(self.place("near"), (2, 10), atol=0.05)
        np.testing.assert_allclose(self.place("far"), (4, 3), atol=0.05)

    def test_impossible_positions(self):
        self.assertIsNone(self.place("near", near=(2, 3)))      # near player on the far side
        self.assertIsNone(self.place("far", far=(9, 3)))        # far outside the court


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Tracking(unittest.TestCase):
    def test_smooths_and_drops_jumps(self):
        tracker = tracking.Tracker()
        for i in range(10):
            tracker.update(i / 25, np.array([3.0, 10.0]))
        np.testing.assert_allclose(tracker.update(0.40, np.array([3.0, 3.0])), (3, 10))    # 7 m in one frame
        moved = tracker.update(0.44, np.array([3.4, 10.0]))
        self.assertTrue(3.0 < moved[0] < 3.4)

    def test_lost_player(self):
        tracker = tracking.Tracker()
        tracker.update(0.0, np.array([3.0, 10.0]))
        self.assertIsNotNone(tracker.update(0.3, None))
        self.assertIsNone(tracker.update(0.6, None))
        np.testing.assert_allclose(tracker.update(0.7, np.array([1.0, 8.0])), (1, 8))


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Heat(unittest.TestCase):
    def test_empty_map(self):
        for view in heatmap.VIEWS:
            self.assertTrue((heatmap.draw(heatmap.Heatmap(), view, 40, (90, 140, 80))[5, 5] == (90, 140, 80)).all())

    def test_views_show_their_own_player(self):
        table = heatmap.Heatmap()
        table.add("near", (2, 10), 1.0)
        floor = np.array((90, 140, 80))
        x, y = heatmap.court_xy((2, 10), "Our side", 40)
        self.assertTrue((heatmap.draw(table, "Our side", 40, floor)[y, x] != floor).any())
        empty = heatmap.draw(heatmap.Heatmap(), "Opponent", 40, floor)
        np.testing.assert_array_equal(heatmap.draw(table, "Opponent", 40, floor), empty)

    def test_a_spot_that_showed_never_vanishes(self):
        table, floor = heatmap.Heatmap(), np.array((90, 140, 80))
        x, y = heatmap.court_xy((1, 8), "Our side", 40)
        table.add("near", (1, 8), 0.1)
        self.assertTrue((heatmap.draw(table, "Our side", 40, floor)[y, x] == floor).all())
        table.add("near", (1, 8), 0.4)
        self.assertFalse((heatmap.draw(table, "Our side", 40, floor)[y, x] == floor).all())
        table.add("near", (4, 12), 600)               # a long time somewhere else
        self.assertFalse((heatmap.draw(table, "Our side", 40, floor)[y, x] == floor).all())

    def test_far_outside_is_ignored(self):
        table = heatmap.Heatmap()
        table.add("near", (50, 50), 1.0)
        self.assertEqual(table.seconds["near"].sum(), 0)


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Program(unittest.TestCase):
    def setUp(self):
        self.image, self.to_pixels = fake_court()
        self.analyzer = pipeline.Analyzer(court.CourtFinder(court_model(self.to_pixels, (8, -8))),
                                          footnet.FootFinder(foot_model(self.to_pixels, (2, 10), (4, 3))))

    def write_clip(self, folder, frames, rate):
        path = Path(folder) / "clip.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (WIDTH, HEIGHT))
        for _ in range(frames):
            writer.write(self.image)
        writer.release()
        return path

    def test_seconds_do_not_depend_on_the_frame_rate(self):
        for rate in (25, 5):
            self.analyzer.reset()
            for i in range(2 * rate + 1):
                result = self.analyzer.process(self.image, i / rate)
            for side in ("near", "far"):
                self.assertAlmostEqual(result.heatmap.seconds[side].sum(), 2.0, delta=0.01)

    def test_snapshot_does_not_change_later(self):
        self.analyzer.process(self.image, 0)
        early = self.analyzer.process(self.image, 0.1)
        self.analyzer.process(self.image, 0.2)
        self.assertAlmostEqual(early.heatmap.seconds["near"].sum(), 0.1, delta=0.01)

    def test_nothing_is_added_after_a_scene_change(self):
        for i in range(26):
            before = self.analyzer.process(self.image, i / 25).heatmap.seconds["near"].sum()
        other = np.full_like(self.image, 60)
        for i in range(26, 101):
            result = self.analyzer.process(other, i / 25)
        self.assertIn("Looking for the court", result.message)
        self.assertLess(result.heatmap.seconds["near"].sum() - before, 1.1)     # two checks, 0.5 s apart

    def test_without_foot_model(self):
        self.analyzer.foot_finder = None
        result = self.analyzer.process(self.image, 0)
        self.assertIsNotNone(result.court_color)
        self.assertEqual(result.players, {})

    def test_plays_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_clip(folder, frames=25, rate=25)
            player = pipeline.Player(path, self.analyzer)
            player.start()
            player.join(timeout=20)
            self.assertTrue(player.finished)
            self.assertIsNone(player.error)
            self.assertGreater(player.latest.heatmap.seconds["near"].sum(), 0.8)
            self.assertEqual(len(list(pipeline.save_heatmaps(player.latest, path, folder).glob("*.png"))), 3)

    def test_replay_needs_no_model(self):
        for i in range(50):
            run = self.analyzer.process(self.image, i / 25)
        self.analyzer.court_finder = self.analyzer.foot_finder = None
        for skip in (1, 7):                         # also on a computer that skips frames
            replay = pipeline.Replay(self.analyzer.moments)
            for i in [*range(0, 49, skip), 49]:
                result = replay.process(self.image, i / 25)
            for side in ("near", "far"):
                np.testing.assert_array_equal(result.heatmap.seconds[side], run.heatmap.seconds[side])
                np.testing.assert_array_equal(result.dots[side], run.dots[side])
            np.testing.assert_array_equal(result.court_color, run.court_color)

    def test_pause_adds_no_time_and_skips_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_clip(folder, frames=10, rate=5)
            player = pipeline.Player(path, self.analyzer)
            player.start()
            while player.latest is None:
                time.sleep(0.01)
            player.pause()
            time.sleep(0.4)                         # the frame that was being processed is ready now
            held = player.latest
            time.sleep(1.0)
            self.assertIs(player.latest, held)
            self.assertFalse(player.finished)
            player.resume()
            player.join(timeout=20)
            self.assertEqual(len(self.analyzer.moments), 10)
            self.assertAlmostEqual(player.latest.heatmap.seconds["near"].sum(), 1.8, delta=0.01)

    def test_stop_while_paused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_clip(folder, frames=10, rate=5)
            player = pipeline.Player(path, self.analyzer)
            player.pause()
            player.start()
            time.sleep(0.5)
            player.stop()
            self.assertFalse(player.is_alive())

    def test_not_a_video(self):
        player = pipeline.Player(__file__, self.analyzer)
        player.start()
        player.join(timeout=20)
        self.assertIn("Cannot read", player.error)


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Picture(unittest.TestCase):
    """src/screen.py and src/recorder.py. The window itself needs a real screen, so it is not tested here."""
    BUTTONS = [("browse", "Browse file...", True), ("replay", "Replay", False), ("quit", "Quit", True)]

    def setUp(self):
        self.screen = screen.Screen()
        self.screen.buttons = self.BUTTONS

    def middle(self, name):
        x0, y0, x1, y1 = self.screen.areas[name]
        return (x0 + x1) // 2, (y0 + y1) // 2

    def test_every_size_and_view(self):
        table = heatmap.Heatmap()
        table.add("near", (3, 10), 1.0)
        full = pipeline.Result(np.zeros((1080, 1920, 3), np.uint8), table, np.array((90, 140, 80)),
                               {"near": (3, 10)}, {"near": (900, 800)})
        for self.screen.result in (None, full):
            for self.screen.view in heatmap.VIEWS:
                for width, height in [(1250, 571), (700, 900), (2561, 1333), (80, 60)]:
                    self.assertEqual(self.screen.draw(width, height).shape, (height, width, 3))
                    for x0, y0, x1, y1 in self.screen.moving():
                        self.assertTrue(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)

    def test_everything_grows_with_the_window(self):
        self.screen.draw(1250, 571)
        small = self.screen.areas["views"]
        self.screen.draw(2500, 1142)
        np.testing.assert_allclose(self.screen.areas["views"], np.multiply(small, 2), atol=2)

    def test_buttons(self):
        self.screen.draw(1250, 571)
        self.assertEqual(self.screen.at(*self.middle("browse")), "browse")
        self.assertEqual(self.screen.at(*self.middle("quit")), "quit")
        self.assertNotIn("replay", self.screen.areas)            # grey, so it cannot be pressed
        self.assertIsNone(self.screen.at(0, 0))
        self.assertNotIn("pause", self.screen.areas)             # nothing plays yet
        for name, items in [("views", list(heatmap.VIEWS)), ("videos", ["a.mp4", "b" * 90 + ".mp4"])]:
            self.assertNotIn((name, items[-1]), self.screen.areas)
            self.screen.open_list, self.screen.videos = name, items
            self.screen.draw(1250, 571)
            for item in items:
                self.assertEqual(self.screen.at(*self.middle((name, item))), (name, item))

    def test_recording_has_the_right_length(self):
        for ffmpeg in {None, recorder.find_ffmpeg()}:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "new folder" / "window.mp4"
                picture = np.full((301, 501, 3), 255, np.uint8)
                video = recorder.Recorder(path, picture, 10.0, ffmpeg)
                for now in (10.01, 10.02, 11.0):                     # faster and slower than the video
                    video.add(picture, now)
                video.add(np.zeros((400, 900, 3), np.uint8), 12.0)   # the window was made larger
                video.close()
                self.assertIsNone(video.error)
                saved = cv2.VideoCapture(str(path))
                seconds = saved.get(cv2.CAP_PROP_FRAME_COUNT) / saved.get(cv2.CAP_PROP_FPS)
                self.assertAlmostEqual(seconds, 2.0, delta=0.1)
                self.assertEqual((saved.get(cv2.CAP_PROP_FRAME_WIDTH), saved.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                 (500, 300))
                saved.release()

    def test_recording_of_a_large_window_is_made_smaller(self):
        with tempfile.TemporaryDirectory() as folder:
            video = recorder.Recorder(Path(folder) / "window.mp4", np.zeros((1644, 3768, 3), np.uint8), 0.0)
            video.close()
            self.assertEqual(video.size, (1920, 838))

    def test_videos_in_a_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("b.MP4", "a.webm", "notes.txt"):
                (Path(folder) / name).touch()
            self.assertEqual([path.name for path in choose.videos_in(Path(folder))], ["a.webm", "b.MP4"])
            self.assertEqual(choose.videos_in(Path(folder) / "missing"), [])


@unittest.skipIf(cv2 is None, "needs torch, opencv-python and pillow")
class Model(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        config = {"channels": [4, 8, 8, 8], "hidden": 16}
        net = model.BaselineCNN(8, (144, 256), **config)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "footnet.pt"
            torch.save({"model": net.state_dict(), "config": config, "size": (144, 256),
                        "y_mean": torch.full((8,), 0.5), "y_std": torch.ones(8)}, path)
            self.assertEqual(model.load_model(path, 8)(np.zeros((1080, 1920, 3), np.uint8)).shape, (8,))
            with self.assertRaises(FileNotFoundError):
                model.load_model(Path(folder) / "other.pt", 8)

    def test_baseline_size(self):
        self.assertEqual(sum(p.numel() for p in model.BaselineCNN(40).parameters()), 2_610_344)

    def test_pixel_error(self):
        self.assertAlmostEqual(metrics.pixel_error([0.50, 0.40], [0.51, 0.42]), 7.71, places=2)


if __name__ == "__main__":
    unittest.main()
