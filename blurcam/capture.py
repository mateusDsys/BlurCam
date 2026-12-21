"""Low-latency camera capture: a thread that always keeps only the newest frame (stale frames are dropped).

Media Foundation in raw mode: the camera's MJPEG is decoded by Windows straight to NV12 and handed over
as-is; the colour conversion runs on the GPU inside the fused graph. Measured at 1440p30 against
DirectShow (which converts to BGR on the CPU): ~27% of one core (app + Windows camera service) instead of ~65%.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import POINTER, byref, c_uint32, c_void_p, c_wchar_p

import cv2
import numpy as np


# ---------- device list in Media Foundation order (the index OpenCV's MSMF backend uses) ----------
class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]

    def __init__(self, s: str):
        import uuid
        u = uuid.UUID(s)
        super().__init__(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))


_SOURCE_TYPE = _GUID("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")     # MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE
_VIDCAP = _GUID("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")          # ..._SOURCE_TYPE_VIDCAP_GUID
_FRIENDLY_NAME = _GUID("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")   # MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME


def _vcall(obj, index: int, restype, *ptrs):
    """Call COM method number `index` (IUnknown counted) on a raw interface pointer; args are ctypes objects
    passed by address."""
    vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, c_void_p, *[c_void_p] * len(ptrs))(vtbl[index])
    return fn(obj, *[ctypes.addressof(p) for p in ptrs])


def list_cameras() -> list[str]:
    try:
        ole32, mfplat, mf = ctypes.windll.ole32, ctypes.windll.mfplat, ctypes.windll.mf
        ole32.CoInitializeEx(None, 0)
        mfplat.MFStartup(0x00020070, 0)
        attrs = c_void_p()
        if mfplat.MFCreateAttributes(byref(attrs), 1) != 0:
            raise OSError
        # IMFAttributes::SetGUID is method 24 (3 IUnknown + 21)
        _vcall(attrs, 24, ctypes.HRESULT, _SOURCE_TYPE, _VIDCAP)
        arr, count = POINTER(c_void_p)(), c_uint32()
        if mf.MFEnumDeviceSources(attrs, byref(arr), byref(count)) != 0:
            raise OSError
        names = []
        for i in range(count.value):
            act = c_void_p(arr[i])
            s, n = c_wchar_p(), c_uint32()
            # IMFAttributes::GetAllocatedString is method 13 (3 + 10)
            _vcall(act, 13, ctypes.HRESULT, _FRIENDLY_NAME, s, n)
            names.append(s.value or f"Câmera {i}")
            ole32.CoTaskMemFree(s)
            _vcall(act, 2, ctypes.c_ulong)                                     # Release
        ole32.CoTaskMemFree(arr)
        _vcall(attrs, 2, ctypes.c_ulong)
        return names or ["Câmera 0"]
    except Exception:
        return [f"Câmera {i}" for i in range(4)]


class Camera(threading.Thread):
    """Delivers NV12 frames: uint8 array of shape (height * 3 / 2, width)."""

    def __init__(self, index: int, width: int, height: int, fps: int):
        super().__init__(daemon=True, name="camera")
        # no hardware acceleration: the D3D11 path copies GPU->CPU and measured slower for MJPEG
        self.cap = cv2.VideoCapture(index, cv2.CAP_MSMF,
                                    [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
        if not self.cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {index} (está em uso por outro app?)")
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)            # raw decoder output (NV12), no CPU conversion
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        fcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.fourcc = "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or "MJPG"

        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._running = True
        self.measured_fps = 0.0

    def _to_nv12(self, raw: np.ndarray) -> np.ndarray | None:
        w, h = self.width, self.height
        n = raw.size
        if n == w * h * 3 // 2:                              # NV12 (normal case)
            return raw.reshape(h * 3 // 2, w)
        if n == w * h * 2:                                   # YUY2 (camera without MJPEG at this size)
            return bgr_to_nv12(cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2))
        if raw.ndim == 3 and raw.shape[2] == 3:              # already BGR
            return bgr_to_nv12(raw)
        return None

    def run(self) -> None:
        n, t0 = 0, time.perf_counter()
        while self._running:
            ok, raw = self.cap.read()
            ts = time.perf_counter()
            frame = self._to_nv12(raw) if ok else None
            if frame is None:
                time.sleep(0.005)
                continue
            with self._cond:
                self._frame, self._ts = frame, ts
                self._seq += 1
                self._cond.notify_all()
            n += 1
            if ts - t0 >= 1.0:
                self.measured_fps = n / (ts - t0)
                n, t0 = 0, ts
        self.cap.release()

    def wait_frame(self, last_seq: int, timeout: float = 1.0):
        """Block until a frame newer than last_seq is available. Returns (frame, timestamp, seq) or None."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != last_seq or not self._running, timeout):
                return None
            if not self._running:
                return None
            return self._frame, self._ts, self._seq

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    """BGR -> full-range BT.601 NV12 (what the MJPEG decoder produces). For tests and fallbacks."""
    h, w = bgr.shape[:2]
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = (b - y) * 0.564 + 128.0
    v = (r - y) * 0.713 + 128.0
    uv = np.stack([u, v], -1).reshape(h // 2, 2, w // 2, 2, 2).mean(axis=(1, 3))   # 2x2 subsample
    out = np.empty((h * 3 // 2, w), np.uint8)
    out[:h] = np.clip(y + 0.5, 0, 255)
    out[h:] = np.clip(uv.reshape(h // 2, w) + 0.5, 0, 255)
    return out
