"""Automatic framing: finds the face a few times per second and moves a crop of the camera image after it.

The crop is taken before the matting model, so the GPU work does not change. A camera mode larger than the
output leaves room to zoom in without losing sharpness.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "assets", "face_detection_yunet_2023mar.onnx")     # OpenCV Zoo, MIT licence
DETECT_EVERY = 0.15     # seconds between detections (~2 ms of CPU each)
LOST_AFTER = 1.5        # seconds without a face before opening up to the whole image
SMOOTH = 0.45           # seconds the crop takes to (nearly) reach its target
MAX_ZOOM = 2.0
FACE_AT = 0.42          # the face centre sits a little above the middle of the picture


class FaceDetector:
    WIDTH = 320

    def __init__(self):
        self._net, self._size = None, None

    def __call__(self, nv12: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Faces as (x, y, w, h) in pixels of the given frame."""
        fh, fw = nv12.shape[0] * 2 // 3, nv12.shape[1]
        w, h = self.WIDTH, max(2, round(self.WIDTH * fh / fw / 2) * 2)
        if self._size != (w, h):
            self._net, self._size = cv2.FaceDetectorYN.create(MODEL, "", (w, h), 0.7), (w, h)
        y = cv2.resize(nv12[:fh], (w, h), interpolation=cv2.INTER_AREA)
        uv = cv2.resize(nv12[fh:].reshape(fh // 2, fw // 2, 2), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(np.vstack([y, uv.reshape(h // 2, w)]), cv2.COLOR_YUV2BGR_NV12)
        found = self._net.detect(bgr)[1]
        k = fw / w
        return [] if found is None else [tuple(float(v) * k for v in f[:4]) for f in found]


def crop_nv12(nv12: np.ndarray, x: float, y: float, k: float, w: int, h: int) -> np.ndarray:
    """w x h picture whose top-left corner is at (x, y), k source pixels per output pixel. Fractions of a pixel
    are respected: rounding them would make slow movements shake."""
    fh, fw = nv12.shape[0] * 2 // 3, nv12.shape[1]
    out = np.empty((h * 3 // 2, w), np.uint8)
    half = (k - 1) / 2                                                  # pixel centres, not corners
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    m = np.array([[k, 0, x + half], [0, k, y + half]], np.float64)
    out[:h] = cv2.warpAffine(nv12[:fh], m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    m[:, 2] = x / 2 + half, y / 2 + half
    uv = cv2.warpAffine(nv12[fh:].reshape(fh // 2, fw // 2, 2), m, (w // 2, h // 2), flags=flags,
                        borderMode=cv2.BORDER_REPLICATE)
    out[h:] = uv.reshape(h // 2, w)
    return out


class Framer:
    """Camera operator. The crop is (centre x, centre y, height) in camera pixels."""

    def __init__(self, closeness: float = 0.5, detect=None):
        self.closeness = closeness          # 0..1, may change at any time
        self._detect = detect or FaceDetector()
        self._now = self._speed = self._target = None
        self._face = None
        self._t = self._t_detect = self._t_seen = 0.0

    def __call__(self, nv12: np.ndarray, w: int, h: int, t: float) -> np.ndarray:
        fh, fw = nv12.shape[0] * 2 // 3, nv12.shape[1]
        whole = np.array([fw / 2, fh / 2, min(fh, fw * h / w)])
        if self._now is None:
            self._now, self._speed, self._target = whole.copy(), np.zeros(3), whole.copy()
            self._t, self._t_detect, self._t_seen = t, -1e9, t
        if t - self._t_detect >= DETECT_EVERY:
            self._t_detect = t
            self._aim(self._detect(nv12), whole, t)
        self._move(min(max(t - self._t, 0.0), 0.1))
        self._t = t

        cx, cy, ch = self._now
        k = ch / h
        x = min(max(cx - k * w / 2, 0.0), fw - k * w)                   # never outside the camera image
        y = min(max(cy - ch / 2, 0.0), fh - ch)
        return crop_nv12(nv12, x, y, k, w, h)

    def _aim(self, faces, whole, t: float) -> None:
        if not faces:
            if t - self._t_seen > LOST_AFTER:
                self._target, self._face = whole.copy(), None
            return
        self._t_seen = t

        def rank(f):                                                    # largest face, but do not hop between similar ones
            near = self._face is not None and (abs(f[0] + f[2] / 2 - self._face[0]) < f[2]
                                               and abs(f[1] + f[3] / 2 - self._face[1]) < f[3])
            return f[2] * f[3] * (1.8 if near else 1.0)
        x, y, fw, fh = max(faces, key=rank)
        self._face = (x + fw / 2, y + fh / 2)

        full = whole[2]
        size = fh * (6.0 - 3.5 * self.closeness)                        # same head size wherever the person sits...
        size = min(size, full / (1.15 + 0.35 * self.closeness))         # ...but always zoomed enough to have room to move
        size = min(max(size, full / MAX_ZOOM, (1.8 - 0.25 * self.closeness) * fh), full)    # ...and never cutting the head
        want = np.array([self._face[0], self._face[1] + (0.5 - FACE_AT) * size, size])
        off = np.abs(want - self._target) / size
        if off[0] > 0.06 or off[1] > 0.06 or off[2] > 0.06:             # ignore small movements
            self._target = want

    def _move(self, dt: float) -> None:
        """Critically damped spring: speeds up and slows down gently and never overshoots."""
        if dt <= 0:
            return
        omega = 4.0 / SMOOTH / 2
        gap = self._now - self._target
        decay = np.exp(-omega * dt)
        temp = (self._speed + omega * gap) * dt
        self._now = self._target + (gap + temp) * decay
        self._speed = (self._speed - omega * temp) * decay
