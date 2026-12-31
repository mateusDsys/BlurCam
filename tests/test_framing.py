"""Automatic framing, with a fake detector: where the crop goes, how it moves and what it delivers."""
import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blurcam import capture, framing
from blurcam.capture import Camera, bgr_to_nv12
from blurcam.engine import nv12_to_bgr
from blurcam.framing import FaceDetector, Framer, crop_nv12

FW, FH, W, H = 1280, 720, 960, 540
FRAME = np.full((FH * 3 // 2, FW), 128, np.uint8)


class FramerTest(unittest.TestCase):
    def setUp(self):
        self.faces, self.t = [], 0.0
        self.framer = Framer(0.5, detect=lambda _: self.faces)

    def run_for(self, seconds, fps=30):
        path = []
        for _ in range(int(seconds * fps)):
            self.t += 1 / fps
            with mock.patch.object(framing, "crop_nv12", lambda f, x, y, k, w, h: (x, y, k)):
                x, y, k = self.framer(FRAME, W, H, self.t)
            self.assertGreaterEqual(min(x, y), 0)                         # never outside the camera image
            self.assertLessEqual(x + k * W, FW + 1e-6)
            self.assertLessEqual(y + k * H, FH + 1e-6)
            path.append((x + k * W / 2, y + k * H / 2, k * H))
        return np.array(path)

    def test_without_a_face_shows_everything(self):
        np.testing.assert_allclose(self.run_for(2)[-1], (640, 360, 720), atol=1e-6)

    def test_zooms_in_and_centres_the_face(self):
        self.faces = [(700, 250, 90, 110)]
        cx, cy, size = self.run_for(3)[-1]
        self.assertAlmostEqual(cx, 745, delta=2)
        self.assertLess(size, 500)
        self.assertAlmostEqual((305 - (cy - size / 2)) / size, framing.FACE_AT, delta=0.02)

    def test_closeness_changes_the_zoom_up_to_the_limit(self):
        self.faces = [(600, 300, 100, 120)]
        sizes = []
        for self.framer.closeness in (0.0, 0.5, 1.0):
            sizes.append(self.run_for(3)[-1][2])
        self.assertGreater(sizes[0], sizes[1]); self.assertGreater(sizes[1], sizes[2])
        self.assertGreaterEqual(sizes[2], FH / framing.MAX_ZOOM - 1)

    def test_person_close_to_the_webcam_is_still_followed(self):
        # REGRESSION (real webcam): a face taking 1/4 of the height gave no zoom, so the picture never moved
        for closeness, zoom in ((0.0, 1.1), (0.5, 1.25), (1.0, 1.4)):
            self.framer.closeness = closeness
            self.faces = [(500, 250, 150, 190)]
            left = self.run_for(3)[-1]
            self.assertGreater(FH / left[2], zoom)
            self.faces = [(700, 250, 150, 190)]
            self.assertGreater(self.run_for(3)[-1][0], left[0] + 40)

    def test_closeness_still_works_with_the_face_filling_half_the_picture(self):
        # REGRESSION (real webcam, face 372 px tall in 720): the slider changed nothing
        self.faces = [(600, 180, 290, 372)]
        zoom = []
        for self.framer.closeness in (0.0, 0.5, 1.0):
            zoom.append(FH / self.run_for(3)[-1][2])
        self.assertGreater(zoom[1], zoom[0] + 0.05)
        self.assertGreater(zoom[2], zoom[1] + 0.05)

    def test_very_close_face_is_never_cut(self):
        self.framer.closeness = 1.0
        self.faces = [(450, 150, 330, 420)]
        self.assertGreaterEqual(self.run_for(3)[-1][2], 420 * 1.5)

    def test_small_head_movements_do_not_move_the_picture(self):
        self.faces = [(600, 300, 100, 120)]
        self.run_for(3)
        moved = []
        for dx in (6, -6, 4, -5) * 3:
            self.faces = [(600 + dx, 300 - dx / 2, 100 + dx / 2, 120 + dx / 2)]
            moved.append(self.run_for(0.3))
        self.assertLess(np.ptp(np.vstack(moved), axis=0).max(), 1.0)

    def test_movement_is_smooth_and_does_not_overshoot(self):
        self.faces = [(500, 300, 100, 120)]
        self.run_for(3)
        self.faces = [(700, 300, 100, 120)]
        x = self.run_for(3)[:, 0]
        step = np.diff(x)
        self.assertGreater(step.min(), -0.01)
        self.assertLess(x.max(), 751)
        self.assertLess(np.abs(np.diff(step)).max(), 4)                   # no jerk, in pixels per frame squared
        self.assertGreater(x[30], 700)                                    # but catches up within a second

    def test_lost_face_holds_then_opens_up(self):
        self.faces = [(600, 300, 100, 120)]
        size = self.run_for(3)[-1][2]
        self.faces = []
        self.assertAlmostEqual(self.run_for(1.2)[-1][2], size, delta=2)
        self.assertAlmostEqual(self.run_for(3)[-1][2], FH, delta=2)

    def test_follows_the_largest_face_without_hopping_between_similar_ones(self):
        a, b = (300, 300, 100, 120), (800, 300, 100, 120)
        self.faces = [a, (800, 300, 60, 72)]
        self.assertLess(self.run_for(3)[-1][0], 500)
        self.faces = [a, (800, 300, 115, 138)]
        self.assertLess(self.run_for(2)[-1][0], 500)
        self.faces = [b]
        self.assertGreater(self.run_for(3)[-1][0], 700)


class CropTest(unittest.TestCase):
    def test_whole_image_is_unchanged(self):
        rng = np.random.default_rng(0)
        f = rng.integers(0, 255, (72, 64), np.uint8)
        np.testing.assert_array_equal(crop_nv12(f, 0, 0, 1.0, 64, 48), f)

    def test_colour_and_brightness_stay_together(self):
        img = np.zeros((96, 128, 3), np.uint8); img[:] = (40, 160, 40)
        img[40:56, 56:72] = (40, 40, 220)
        out = nv12_to_bgr(crop_nv12(bgr_to_nv12(img), 32, 24, 0.5, 128, 96)).astype(int)    # 2x zoom on the middle
        red = out[..., 2] > 130
        ys, xs = np.nonzero(red)
        self.assertAlmostEqual(xs.mean(), 63.5, delta=1.5); self.assertAlmostEqual(ys.mean(), 47.5, delta=1.5)
        self.assertAlmostEqual(red.sum(), 32 * 32, delta=200)

    def test_real_detector_loads_and_finds_nothing_in_a_grey_image(self):
        self.assertEqual(FaceDetector()(FRAME), [])


class CameraTest(unittest.TestCase):
    def camera(self, modes, asked=(W, H), slow=()):
        class Webcam:
            def __init__(s, *_): s.p = {}
            def isOpened(s): return True
            def set(s, k, v): s.p[k] = v
            def release(s): pass

            def get(s, k):
                w, h = s.p.get(cv2.CAP_PROP_FRAME_WIDTH, 0), s.p.get(cv2.CAP_PROP_FRAME_HEIGHT, 0)
                m = min(modes, key=lambda m: abs(m[0] - w) + abs(m[1] - h))
                return {cv2.CAP_PROP_FRAME_WIDTH: m[0], cv2.CAP_PROP_FRAME_HEIGHT: m[1],
                        cv2.CAP_PROP_FPS: 5 if m in slow else 30}.get(k, 0)
        with mock.patch.object(capture.cv2, "VideoCapture", Webcam):
            cam = Camera(0, *asked, 30, framer=Framer(detect=lambda _: []))
        return cam.native, (cam.width, cam.height)

    def test_captures_larger_to_leave_room_for_the_zoom(self):
        self.assertEqual(self.camera(((960, 540), (1280, 720), (1920, 1080))), ((1280, 720), (960, 540)))
        self.assertEqual(self.camera(((1280, 720), (1920, 1080)), (1280, 720)), ((1920, 1080), (1280, 720)))

    def test_does_not_trade_frame_rate_for_size(self):
        self.assertEqual(self.camera(((1280, 720), (1920, 1080)), (1280, 720), slow=((1920, 1080),)),
                         ((1280, 720), (1280, 720)))


if __name__ == "__main__":
    unittest.main()
