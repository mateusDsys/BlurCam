"""Inference engine: one ONNX Runtime session (DirectML on the RX 9070 XT) running the fused graph."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from .graph_builder import build_fused_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")

MODELS = {
    "mobilenetv3": "rvm_mobilenetv3_fp16.onnx",   # fastest, very good
    "resnet50": "rvm_resnet50_fp16.onnx",         # best edges/hair, heavier
    "mobilenetv3_fp32": "rvm_mobilenetv3_fp32.onnx",  # fallback if fp16 misbehaves on a driver
}


@dataclass
class EffectParams:
    mode: str = "blur"            # blur | image | color | off
    blur_strength: float = 0.6    # 0..1
    edge_tightness: float = 0.15  # 0..1 : crushes semi-transparent alpha -> cleaner, harder edges
    use_fgr: float = 0.0          # 0..1 : use RVM's predicted foreground colours (reduces colour spill)
    internal_short_side: int = 288  # RVM internal size (short side). 288 measured best for upper-body framing
    stabilize: float = 0.5        # 0..1 : temporal edge stabiliser (anti-shimmer)
    mask_view: bool = False       # diagnostics: show the alpha mask
    mirror: bool = False
    bokeh: bool = True            # lens-like (disc) background blur instead of gaussian
    light_wrap: float = 0.3       # 0..1 : background light blended into the subject's outline
    tta: bool = True              # RVM also reads the mirrored frame; averaged mattes: fewer holes/flicker, +3 ms


def fused_path_for(model_key: str, tta: bool = False) -> str:
    base = MODELS[model_key]
    src = os.path.join(MODELS_DIR, base)
    dst = os.path.join(MODELS_DIR, "fused_" + ("tta_" if tta else "") + base)
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(
        os.path.join(os.path.dirname(__file__), "graph_builder.py")
    ):
        build_fused_model(src, dst + ".tmp", tta=tta)
        os.replace(dst + ".tmp", dst)      # closing the app halfway never leaves a broken model behind
    return dst


def available_providers() -> list[str]:
    return ort.get_available_providers()


class MattingEngine:
    def __init__(self, model_key: str = "mobilenetv3", device_id: int = 0, prefer: str = "dml",
                 tta: bool = False):
        self._tta = tta
        path = fused_path_for(model_key, tta)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False                      # required by DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3

        avail = ort.get_available_providers()
        providers: list = []
        if prefer == "migraphx" and "MIGraphXExecutionProvider" in avail:
            providers.append(("MIGraphXExecutionProvider", {"device_id": device_id}))
        if "DmlExecutionProvider" in avail:
            providers.append(("DmlExecutionProvider", {"device_id": device_id}))
        providers.append("CPUExecutionProvider")

        self._path, self._so, self._providers = path, so, providers
        self._create_session()
        self.provider = self.sess.get_providers()[0]
        self.model_key = model_key

        types = {i.name: i.type for i in self.sess.get_inputs()}
        self.T = np.float16 if types["r1i"] == "tensor(float16)" else np.float32
        self._shape = None
        self._bg_key = None
        self._bg_val = None
        self._dev = "dml" if self.provider.startswith("Dml") else "cpu"
        self._compiled_for = None      # (h, w, ratio) the DirectML kernels were optimised for
        self.reset()

    def _create_session(self) -> None:
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(self._path, self._so, providers=self._providers)
        self.io = self.sess.io_binding()
        self.load_ms = (time.perf_counter() - t0) * 1000

    def _gpu(self, arr: np.ndarray) -> ort.OrtValue:
        return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), self._dev, 0)

    def reset(self) -> None:
        z = self._gpu(np.zeros((1, 1, 1, 1), self.T))
        self.rec = [z, z, z, z]
        h, w = self._shape or (2, 2)
        self.alpha_state = self._gpu(np.zeros((1, 1, h, w), self.T))

    def _bg(self, bg_bgr: np.ndarray | None, h: int, w: int) -> ort.OrtValue:
        """Background image uploaded to the GPU once and reused (it only changes when the user picks another)."""
        key = self._bg_key
        if key is None or key[0] is not bg_bgr or key[1] != (h, w):   # holds a ref, so identity is reliable
            arr = bg_bgr[None] if bg_bgr is not None else np.zeros((1, h, w, 3), np.uint8)
            self._bg_val, self._bg_key = self._gpu(arr), (bg_bgr, (h, w))
        return self._bg_val

    def run(self, frame_nv12: np.ndarray, bg_bgr: np.ndarray | None, p: EffectParams) -> np.ndarray:
        """frame_nv12: camera frame, uint8 (H*3/2, W), full-range NV12 (see capture.bgr_to_nv12)."""
        h, w = frame_nv12.shape[0] * 2 // 3, frame_nv12.shape[1]
        if self._shape != (h, w):
            self._shape = (h, w)
            self.reset()

        T = self.T
        if p.mode == "off":           # alpha forced to 1 -> camera passthrough, still converted to NV12 on GPU
            lo, hi = -100.0, -99.0
        else:
            lo = 0.5 * p.edge_tightness
            hi = 1.0 - 0.35 * p.edge_tightness
        # blur strength -> extra downscale factor applied after the fixed 4x pooling
        s = float(np.interp(p.blur_strength, [0.0, 1.0], [1.0, 0.18]))
        ratio = min(1.0, p.internal_short_side / min(h, w))
        # DirectML only builds its fast fused kernels for the first tensor shapes a session sees;
        # a different RVM internal size afterwards runs ~2.5x slower. Recreate the session instead (~0.3 s, once).
        if p.tta != self._tta:        # different graph file -> new session (~0.3 s)
            self._tta = p.tta
            self._path = fused_path_for(self.model_key, p.tta)
            self._compiled_for = None
            self._create_session()
            self.reset()
        key = (h, w, ratio)
        if self._compiled_for is None:
            self._compiled_for = key
        elif self._compiled_for != key:
            self._create_session()
            self._compiled_for = key
            self.reset()
        use_img = p.mode in ("image", "color") and bg_bgr is not None

        io = self.io
        io.bind_cpu_input("frame", np.ascontiguousarray(frame_nv12))
        io.bind_ortvalue_input("bg_image", self._bg(bg_bgr if use_img else None, h, w))
        small = {
            "alpha_lo": np.array([lo], T),
            "alpha_inv_range": np.array([1.0 / max(hi - lo, 1e-3)], T),
            "bg_mix": np.array([0.0 if use_img else 1.0], T),
            "fgr_mix": np.array([p.use_fgr], T),
            "blur_scales": np.array([1.0, 1.0, s, s], np.float32),
            "downsample_ratio": np.array([ratio], np.float32),
            "stab_strength": np.array([0.8 * p.stabilize], T),
            "mask_view": np.array([1.0 if p.mask_view else 0.0], T),
            "bokeh": np.array([1.0 if p.bokeh else 0.0], T),
            "mirror": np.array([1.0 if p.mirror else 0.0], T),
            "wrap_strength": np.array([p.light_wrap if p.mode != "off" else 0.0], T),
        }
        for k, v in small.items():
            io.bind_cpu_input(k, v)
        for i, r in enumerate(self.rec, 1):
            io.bind_ortvalue_input(f"r{i}i", r)
        io.bind_ortvalue_input("alpha_prev", self.alpha_state)

        io.bind_output("out_nv12")                       # -> CPU (goes to the virtual camera)
        for i in range(1, 5):
            io.bind_output(f"r{i}o", self._dev)          # recurrent state stays on the GPU
        io.bind_output("alpha_state", self._dev)
        self.sess.run_with_iobinding(io)
        outs = io.get_outputs()
        self.rec = list(outs[1:5])
        self.alpha_state = outs[5]
        return outs[0].numpy()  # NV12, shape (H*3/2, W)


def nv12_to_bgr(nv12: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
