"""Camera, processing thread and virtual camera, with the devices replaced by fakes."""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blurcam import capture, pipeline, vcam
from blurcam.capture import Camera, bgr_to_nv12
from blurcam.engine import EffectParams, nv12_to_bgr
from blurcam.pipeline import Pipeline, PipelineConfig, cover_resize, load_image


class FakeDevice:
    """cv2.VideoCapture lookalike that hands out numbered NV12 frames."""
    opened = True

    def __init__(self, *_):
        self.props, self.n, self.released = {}, 0, False

    def isOpened(self): return self.opened
    def set(self, k, v): self.props[k] = v
    def get(self, k): return self.props.get(k, 0)
    def release(self): self.released = True

    def read(self):
        time.sleep(0.002)
        self.n += 1
        w, h = int(self.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return True, np.full((1, w * h * 3 // 2), self.n % 256, np.uint8)


class CaptureTest(unittest.TestCase):
    def camera(self, w=64, h=48):
        with mock.patch.object(capture.cv2, "VideoCapture", FakeDevice):
            return Camera(0, w, h, 30)

    def test_nv12_conversion_matches_known_colours(self):
        for bgr, y in (((255, 255, 255), 255), ((0, 0, 0), 0), ((0, 0, 255), 76), ((0, 255, 0), 150), ((255, 0, 0), 29)):
            img = np.empty((4, 4, 3), np.uint8); img[:] = bgr
            nv = bgr_to_nv12(img)
            self.assertEqual(nv.shape, (6, 4))
            self.assertAlmostEqual(int(nv[0, 0]), y, delta=1)          # BT.601 full range
        self.assertEqual(nv[4, 0], 255)                                # blue: U at the top, V below the middle
        self.assertLess(nv[4, 1], 128)

    def test_every_camera_pixel_format_becomes_nv12(self):
        cam = self.camera()
        for raw in (np.zeros((1, 64 * 48 * 3 // 2), np.uint8), np.zeros((48, 64, 2), np.uint8),
                    np.zeros((48, 64, 3), np.uint8)):
            self.assertEqual(cam._to_nv12(raw).shape, (72, 64))
        self.assertIsNone(cam._to_nv12(np.zeros((1, 10), np.uint8)))   # damaged frame: dropped

    def test_late_frames_are_dropped_not_queued(self):
        cam = self.camera()
        cam.start()
        _, _, first = cam.wait_frame(0)
        time.sleep(0.1)
        _, _, second = cam.wait_frame(first)
        self.assertGreater(second, first + 1)
        cam.stop(); cam.join(2)
        self.assertTrue(cam.cap.released)
        self.assertIsNone(cam.wait_frame(second))

    def test_webcam_without_the_requested_size_still_delivers_it(self):
        class Webcam(FakeDevice):                                      # like a real one: 540p becomes 960x720
            modes = ((640, 480), (960, 720), (1280, 720))

            def get(self, k):
                w, h = self.props.get(cv2.CAP_PROP_FRAME_WIDTH), self.props.get(cv2.CAP_PROP_FRAME_HEIGHT)
                m = min(self.modes, key=lambda m: abs(m[0] - w) + abs(m[1] - h)) if w and h else (0, 0)
                return {cv2.CAP_PROP_FRAME_WIDTH: m[0], cv2.CAP_PROP_FRAME_HEIGHT: m[1]}.get(k, 0)

        for asked, native, given in (((960, 540), (1280, 720), (960, 540)), ((1280, 720), (1280, 720), (1280, 720)),
                                     ((1920, 1080), (1280, 720), (1280, 720))):
            with mock.patch.object(capture.cv2, "VideoCapture", Webcam):
                cam = Camera(0, *asked, 30)
            self.assertEqual((cam.native, (cam.width, cam.height)), (native, given))
            cam.start()
            frame, _, _ = cam.wait_frame(0)
            cam.stop(); cam.join(2)
            self.assertEqual(frame.shape, (given[1] * 3 // 2, given[0]))

    def test_shrinking_keeps_proportions_and_colours(self):
        img = np.zeros((96, 128, 3), np.uint8); img[:] = (40, 120, 200)
        img[32:64, 48:80] = (255, 255, 255)                            # centred square
        out = nv12_to_bgr(capture.shrink_nv12(bgr_to_nv12(img), 64, 36)).astype(int)
        white = out.min(axis=2) > 200
        self.assertAlmostEqual(white.any(axis=0).sum(), white.any(axis=1).sum(), delta=2)
        self.assertAlmostEqual(np.flatnonzero(white.any(axis=0)).mean(), 31.5, delta=1)

    def test_camera_in_use_gives_a_clear_error(self):
        with mock.patch.object(FakeDevice, "opened", False), self.assertRaisesRegex(RuntimeError, "em uso"):
            self.camera()


class FakeCamera:
    def __init__(self, index, w, h, fps, framer=None):
        self.width, self.height, self.fps, self.fourcc, self.measured_fps = w, h, fps, "MJPG", fps
        self.native = (w, h)
        self.stopped = False
        FakeCamera.last = self

    def start(self): pass
    def stop(self): self.stopped = True
    def join(self, timeout=None): pass

    def wait_frame(self, seq):
        time.sleep(0.005)
        return np.zeros((self.height * 3 // 2, self.width), np.uint8), time.perf_counter(), seq + 1


class FakeEngine:
    provider = "FakeExecutionProvider"
    def __init__(self, *_, **__): self.resets = 0; FakeEngine.last = self
    def reset(self): self.resets += 1
    def run(self, frame, bg, p): return frame


class FakeVirtualCam:
    device = "fake"
    def __init__(self, *_): self.sent, self.closed = 0, False; FakeVirtualCam.last = self
    def send(self, frame): self.sent += 1
    def close(self): self.closed = True


class PipelineTest(unittest.TestCase):
    def run_pipeline(self, until=lambda p: p.stats.out_fps > 0, camera=FakeCamera, vc=FakeVirtualCam):
        with mock.patch.object(pipeline, "MattingEngine", FakeEngine), mock.patch.object(pipeline, "Camera", camera), \
                mock.patch.object(vcam, "VirtualCam", vc):
            p = Pipeline(PipelineConfig(width=64, height=48, fps=30), EffectParams())
            p.start()
            end = time.time() + 5
            while time.time() < end and not until(p) and p.is_alive():
                time.sleep(0.01)
            seen = vars(p.stats).copy()
            p.stop(); p.join(3)
            self.assertFalse(p.is_alive())
        return p, seen

    def test_frames_reach_the_virtual_camera_and_everything_is_released(self):
        p, seen = self.run_pipeline()
        self.assertEqual(seen["status"], "rodando")
        self.assertGreater(FakeVirtualCam.last.sent, 0)
        self.assertTrue(FakeVirtualCam.last.closed)
        self.assertTrue(FakeCamera.last.stopped)
        self.assertEqual(p.latest_preview().shape, (72, 64))
        self.assertEqual(p.stats.status, "parado")

    def test_without_obs_the_preview_still_works(self):
        def no_obs(*_):
            raise RuntimeError("sem driver")
        p, seen = self.run_pipeline(vc=no_obs)
        self.assertEqual(seen["status"], "rodando")
        self.assertIn("sem driver", seen["vcam"])
        self.assertIsNotNone(p.latest_preview())

    def test_camera_failure_is_reported(self):
        def broken(*_, **__):
            raise RuntimeError("sem câmera")
        _, seen = self.run_pipeline(until=lambda p: p.stats.status == "erro", camera=broken)
        self.assertEqual((seen["status"], seen["error"]), ("erro", "sem câmera"))

    def test_camera_that_opens_but_sends_nothing_is_reported(self):
        # Windows lets a camera in use by another app be opened; it just never delivers a frame
        class Silent(FakeCamera):
            def wait_frame(self, seq):
                time.sleep(0.01)
        with mock.patch.object(pipeline, "NO_IMAGE_AFTER", 0.2, create=True):
            _, seen = self.run_pipeline(until=lambda p: p.stats.status == "erro", camera=Silent)
        self.assertEqual(seen["status"], "erro")
        self.assertIn("outro app", seen["error"])

    def test_background_follows_the_mode_and_the_users_choice(self):
        p = Pipeline(PipelineConfig(), EffectParams())
        self.assertIsNone(p._background(8, 6, "blur"))
        self.assertIsNone(p._background(8, 6, "image"))                # no image picked yet
        p.set_color((1, 2, 3))
        self.assertEqual(p._background(8, 6, "color")[0, 0].tolist(), [1, 2, 3])
        p.set_color((4, 5, 6))
        first = p._background(8, 6, "color")
        self.assertEqual(first[0, 0].tolist(), [4, 5, 6])
        self.assertIs(p._background(8, 6, "color"), first)             # reused: the engine uploads it only once

    def test_image_covers_the_frame_without_distortion(self):
        img = np.zeros((100, 400, 3), np.uint8)
        img[:, 150:250] = 255                                          # centre square
        out = cover_resize(img, 100, 100)
        self.assertEqual(out.shape, (100, 100, 3))
        self.assertEqual(out.min(), 255)

    def test_image_paths_with_accents_and_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "praça ção.png")
            cv2.imencode(".png", np.full((4, 4, 3), 9, np.uint8))[1].tofile(path)
            self.assertEqual(load_image(path)[0, 0].tolist(), [9, 9, 9])
            with open(path, "wb") as f:
                f.write(b"not an image")
            self.assertIsNone(load_image(path))
            self.assertIsNone(load_image(os.path.join(d, "missing.png")))


class VirtualCamTest(unittest.TestCase):
    def test_uses_obs_in_nv12(self):
        with mock.patch.object(vcam.pyvirtualcam, "Camera") as cam:
            vcam.VirtualCam(64, 48, 30)
        self.assertEqual(cam.call_args.args, (64, 48, 30))
        self.assertEqual(cam.call_args.kwargs, {"fmt": vcam.pyvirtualcam.PixelFormat.NV12, "backend": "obs"})


if __name__ == "__main__":
    unittest.main()
