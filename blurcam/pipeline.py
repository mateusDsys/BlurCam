"""Processing thread: camera -> GPU matting/composite -> virtual camera + preview."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .capture import Camera
from .engine import EffectParams, MattingEngine
from .framing import Framer


NO_IMAGE_AFTER = 5.0       # seconds without a frame before giving up on the camera


@dataclass
class PipelineConfig:
    camera_index: int = 0
    width: int = 1920
    height: int = 1080
    fps: int = 60
    model: str = "mobilenetv3"
    virtual_cam: bool = True
    follow_face: bool = False
    closeness: float = 0.5        # 0..1, how tight the automatic framing is


@dataclass
class Stats:
    cam_fps: float = 0.0
    out_fps: float = 0.0
    gpu_ms: float = 0.0
    latency_ms: float = 0.0       # capture -> frame handed to virtual camera
    resolution: str = ""
    provider: str = ""
    vcam: str = ""
    error: str = ""
    status: str = "parado"


def load_image(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)          # works with non-ASCII paths
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def cover_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x, y = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(img[y:y + h, x:x + w])


class Pipeline(threading.Thread):
    def __init__(self, cfg: PipelineConfig, params: EffectParams):
        super().__init__(daemon=True, name="pipeline")
        self.cfg = cfg
        self.params = params
        self.stats = Stats()
        self._running = True
        self._lock = threading.Lock()
        self._preview: np.ndarray | None = None
        self._bg_path: str | None = None
        self._bg_color = (0, 177, 64)          # BGR, chroma green by default
        self._bg_cache: tuple | None = None    # (key, image)
        self._reset_flag = False
        self._framer = Framer(cfg.closeness) if cfg.follow_face else None

    # ---- called from UI thread ----
    def set_params(self, p: EffectParams) -> None:
        self.params = replace(p)

    def set_background(self, path: str | None) -> None:
        self._bg_path = path
        self._bg_cache = None

    def set_color(self, bgr: tuple) -> None:
        self._bg_color = bgr
        self._bg_cache = None

    def set_closeness(self, closeness: float) -> None:
        if self._framer:
            self._framer.closeness = closeness

    def reset_state(self) -> None:
        self._reset_flag = True

    def latest_preview(self) -> np.ndarray | None:
        with self._lock:
            return self._preview

    def stop(self) -> None:
        self._running = False

    # ---- worker ----
    def _background(self, w: int, h: int, mode: str) -> np.ndarray | None:
        key = (mode, w, h, self._bg_path if mode == "image" else self._bg_color)
        if self._bg_cache and self._bg_cache[0] == key:
            return self._bg_cache[1]
        img = None
        if mode == "image" and self._bg_path:
            src = load_image(self._bg_path)
            if src is not None:
                img = cover_resize(src, w, h)
        elif mode == "color":
            img = np.empty((h, w, 3), np.uint8)
            img[:] = self._bg_color
        self._bg_cache = (key, img)
        return img

    def run(self) -> None:
        cam = vcam = None
        try:
            self.stats.status = "carregando modelo na GPU..."
            engine = MattingEngine(self.cfg.model, tta=self.params.tta)
            self.stats.provider = engine.provider.replace("ExecutionProvider", "")

            self.stats.status = "abrindo câmera..."
            cam = Camera(self.cfg.camera_index, self.cfg.width, self.cfg.height, self.cfg.fps,
                         framer=self._framer)
            cam.start()
            w, h = cam.width, cam.height
            self.stats.resolution = f"{w}x{h} @ {cam.fps:.0f} ({cam.fourcc})" + (
                "" if cam.native == (w, h) else f", captura em {cam.native[0]}x{cam.native[1]}")

            # warm-up: DirectML compiles kernels for the shape on the first run
            self.stats.status = "aquecendo GPU..."
            dummy = np.full((h * 3 // 2, w), 128, np.uint8)      # grey NV12
            for _ in range(3):
                engine.run(dummy, None, self.params)
            engine.reset()

            if self.cfg.virtual_cam:
                from .vcam import VirtualCam
                try:
                    vcam = VirtualCam(w, h, cam.fps)
                    self.stats.vcam = vcam.device
                except Exception as e:  # keep running with preview only
                    self.stats.vcam = f"indisponível: {e}"

            self.stats.status = "rodando"
            seq, n, t_fps = 0, 0, time.perf_counter()
            gpu_acc = lat_acc = 0.0
            last_frame = t_fps
            while self._running:
                got = cam.wait_frame(seq)
                if got is None:
                    if time.perf_counter() - last_frame > NO_IMAGE_AFTER:
                        raise RuntimeError("A câmera não está mandando imagem. Feche outro app que esteja usando "
                                           "a câmera e confira o cabo.")
                    continue
                last_frame = time.perf_counter()
                frame, ts, seq = got
                p = self.params
                if self._reset_flag:
                    engine.reset()
                    self._reset_flag = False

                t0 = time.perf_counter()
                out = engine.run(frame, self._background(w, h, p.mode), p)   # NV12
                t1 = time.perf_counter()

                if vcam is not None:
                    vcam.send(out)
                t2 = time.perf_counter()
                with self._lock:
                    self._preview = out

                gpu_acc += t1 - t0
                lat_acc += t2 - ts
                n += 1
                if t2 - t_fps >= 0.5:
                    self.stats.out_fps = n / (t2 - t_fps)
                    self.stats.gpu_ms = gpu_acc / n * 1000
                    self.stats.latency_ms = lat_acc / n * 1000
                    self.stats.cam_fps = cam.measured_fps
                    n, gpu_acc, lat_acc, t_fps = 0, 0.0, 0.0, t2
        except Exception as e:
            self.stats.error = str(e)
            self.stats.status = "erro"
        finally:
            if cam is not None:
                cam.stop()
                cam.join(timeout=2)
            if vcam is not None:
                vcam.close()
            if self.stats.status != "erro":
                self.stats.status = "parado"
