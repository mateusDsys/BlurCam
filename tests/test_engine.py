"""Fused graph and engine, on the CPU with a tiny stand-in for RVM: no GPU, camera or model download needed.

The stand-in "recognises" as person whatever is bright red, so each test knows exactly what must be cut out.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blurcam import engine
from blurcam.capture import bgr_to_nv12
from blurcam.engine import EffectParams, MattingEngine, nv12_to_bgr

H, W = 64, 96
PERSON = (0, 0, 255)          # BGR
WALL = (0, 128, 0)


def write_stub_rvm(path):
    F = TensorProto.FLOAT
    vi = helper.make_tensor_value_info
    rec_in = [vi(f"r{i}i", F, [f"r{i}{d}" for d in "nchw"]) for i in range(1, 5)]
    rec_out = [vi(f"r{i}o", F, [f"r{i}{d}" for d in "nchw"]) for i in range(1, 5)]
    ints = lambda n, v: numpy_helper.from_array(np.array([v], np.int64), n)
    nodes = [helper.make_node("Slice", ["src", "zero", "one_i", "one_i"], ["pha"]),       # red channel = alpha
             helper.make_node("Identity", ["src"], ["fgr"])]
    nodes += [helper.make_node("Identity", [f"r{i}i"], [f"r{i}o"]) for i in range(1, 5)]
    g = helper.make_graph(nodes, "stub",
                          [vi("src", F, ["N", 3, "Hs", "Ws"]), *rec_in, vi("downsample_ratio", F, [1])],
                          [vi("fgr", F, ["N", 3, "Hs", "Ws"]), vi("pha", F, ["N", 1, "Hs", "Ws"]), *rec_out],
                          [ints("zero", 0), ints("one_i", 1)])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)])
    m.ir_version = 8
    onnx.save(m, path)


def scene(person_left=True):
    img = np.empty((H, W, 3), np.uint8)
    img[:] = WALL
    img[:, slice(0, W // 2) if person_left else slice(W // 2, W)] = PERSON
    return img


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        write_stub_rvm(os.path.join(cls.dir.name, "stub.onnx"))
        for p in (mock.patch.object(engine, "MODELS_DIR", cls.dir.name),
                  mock.patch.dict(engine.MODELS, {"stub": "stub.onnx"}),
                  mock.patch.object(engine.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])):
            p.start()
            cls.addClassCleanup(p.stop)

    def run_once(self, img, bg=None, tta=False, frames=1, **kw):
        kw = {"stabilize": 0.0, "light_wrap": 0.0, "edge_tightness": 0.0, **kw}
        e = MattingEngine("stub", tta=tta)
        for _ in range(frames):
            out = e.run(bgr_to_nv12(img), bg, EffectParams(tta=tta, **kw))
        return nv12_to_bgr(out).astype(int)

    def assertColor(self, pixels, bgr, tol=12):
        got = pixels.reshape(-1, 3).mean(axis=0)
        self.assertLess(np.abs(got - np.array(bgr)).max(), tol, f"{got} != {bgr}")

    def test_off_returns_the_camera_image(self):
        out = self.run_once(scene(), mode="off")
        self.assertEqual(out.shape, (H, W, 3))
        self.assertColor(out[8:-8, 8:40], PERSON)
        self.assertColor(out[8:-8, 56:-8], WALL)

    def test_background_is_replaced_and_the_person_stays(self):
        bg = np.empty((H, W, 3), np.uint8); bg[:] = (200, 120, 40)
        for tta in (False, True):
            out = self.run_once(scene(), bg, tta=tta, mode="image")
            self.assertColor(out[8:-8, 8:40], PERSON)
            self.assertColor(out[8:-8, 56:-8], (200, 120, 40))

    def test_mirror_swaps_the_sides(self):
        out = self.run_once(scene(person_left=True), mode="off", mirror=True)
        self.assertColor(out[8:-8, 56:-8], PERSON)
        self.assertColor(out[8:-8, 8:40], WALL)

    def test_mask_view_is_white_on_the_person_and_black_elsewhere(self):
        out = self.run_once(scene(), mode="blur", mask_view=True)
        self.assertColor(out[8:-8, 8:40], (255, 255, 255))
        self.assertColor(out[8:-8, 56:-8], (0, 0, 0))

    def test_blur_smooths_the_background_only(self):
        img = scene()
        img[::8, W // 2:] = (0, 255, 0)                       # detail on the wall
        img[4::8, :W // 2] = (90, 90, 255)                    # detail on the person
        plain, out = self.run_once(img, mode="off"), self.run_once(img, mode="blur", blur_strength=1.0)
        self.assertLess(out[8:-8, 64:-8, 1].std(), 0.3 * plain[8:-8, 64:-8, 1].std())
        self.assertGreater(out[8:-8, 8:40, 1].std(), 0.8 * plain[8:-8, 8:40, 1].std())

    def test_blur_does_not_leak_the_person_into_the_background(self):
        out = self.run_once(scene(), mode="blur", blur_strength=1.0, edge_tightness=0.15)     # app default
        self.assertLess(out[8:-8, W // 2 + 4:W // 2 + 12, 2].mean(), 25)       # no red halo

    def test_changing_the_resolution_keeps_working(self):
        e = MattingEngine("stub")
        for h, w in ((64, 96), (128, 160), (64, 96)):
            self.assertEqual(e.run(np.full((h * 3 // 2, w), 128, np.uint8), None, EffectParams(tta=False)).shape,
                             (h * 3 // 2, w))

    def test_an_interrupted_build_does_not_leave_a_broken_model(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(engine, "MODELS_DIR", d):
            def dies_halfway(src, dst, tta=False):
                with open(dst, "wb") as f:
                    f.write(b"half")
                raise KeyboardInterrupt
            with mock.patch.object(engine, "build_fused_model", dies_halfway), self.assertRaises(KeyboardInterrupt):
                engine.fused_path_for("stub")
            self.assertFalse(os.path.exists(os.path.join(d, "fused_stub.onnx")))


if __name__ == "__main__":
    unittest.main()
