"""Picks the settings this PC can hold by timing the real graph on its GPU (no camera needed).

Measuring instead of looking the GPU up in a table: new cards need no update here, and shared memory,
power limits and driver differences are already in the number.
"""
from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .engine import EffectParams, MattingEngine


@dataclass(frozen=True)
class Candidate:
    width: int
    height: int
    fps: int
    model: str
    side: int       # RVM internal size (short side)
    tta: bool


@dataclass(frozen=True)
class Result:
    candidate: Candidate
    ms: float       # median time per frame
    fits: bool      # False: even the lightest candidate is too slow for its frame rate


# best quality first; the first one that fits is used
LADDER = (
    Candidate(2560, 1440, 30, "resnet50", 288, True),
    Candidate(1920, 1080, 30, "resnet50", 288, True),
    Candidate(1920, 1080, 30, "resnet50", 288, False),
    Candidate(1920, 1080, 30, "mobilenetv3", 288, False),
    Candidate(1280, 720, 30, "resnet50", 288, False),
    Candidate(1280, 720, 30, "mobilenetv3", 288, False),
    Candidate(1280, 720, 30, "mobilenetv3", 216, False),
    Candidate(960, 540, 30, "mobilenetv3", 288, False),
    Candidate(960, 540, 30, "mobilenetv3", 216, False),
    Candidate(640, 360, 30, "mobilenetv3", 216, False),
)
LOAD = 0.8          # share of the frame time the GPU may use; the rest is left for the call, browser, etc.


def budget_ms(c: Candidate) -> float:
    return 1000.0 / c.fps * LOAD


def measure_ms(c: Candidate) -> float:
    """Median time per frame. Stops early when the candidate is clearly too slow."""
    engine = MattingEngine(c.model, tta=c.tta)
    params = EffectParams(internal_short_side=c.side, tta=c.tta)
    frame = np.full((c.height * 3 // 2, c.width), 128, np.uint8)      # grey NV12; the cost does not depend on content
    for _ in range(3):                                                # DirectML compiles kernels on the first runs
        engine.run(frame, None, params)
    times: list[float] = []
    end = time.perf_counter() + 1.0
    while len(times) < 5 or time.perf_counter() < end:
        t = time.perf_counter()
        engine.run(frame, None, params)
        times.append((time.perf_counter() - t) * 1000)
        if len(times) == 3 and min(times) > 1.3 * budget_ms(c):
            break
    return float(np.median(times))


def choose(measure: Callable[[Candidate], float], cancelled: Callable[[], bool] = lambda: False,
           on_step: Callable[[Candidate], None] = lambda c: None) -> Result | None:
    """First candidate of LADDER that fits, else the last one with fits=False. None if cancelled."""
    result = None
    for c in LADDER:
        if cancelled():
            return None
        on_step(c)
        ms = measure(c)
        result = Result(c, ms, ms <= budget_ms(c))
        if result.fits:
            break
    return result


class AutoTuner(threading.Thread):
    """Runs choose() in the background. The window polls done/step/result/error."""

    def __init__(self):
        super().__init__(daemon=True, name="autotune")
        self.result: Result | None = None
        self.error = ""
        self.step = ""
        self.progress = 0.0
        self.done = False
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _on_step(self, c: Candidate) -> None:
        self.step = f"{c.height}p"
        self.progress = (LADDER.index(c) + 1) / (len(LADDER) + 1)

    def run(self) -> None:
        try:
            self.result = choose(measure_ms, self._cancel.is_set, self._on_step)
        except Exception as e:
            self.error = str(e)
        finally:
            self.done = True


# ---------- hardware names: shown in the window and used to notice a hardware change ----------
def gpu_name() -> str:
    """Name of DXGI adapter 0, the one DirectML uses for device_id 0."""
    try:
        from .capture import _GUID
        ptr = ctypes.c_void_p

        def call(obj, index, *args):
            types = [ctypes.c_uint32 if isinstance(a, int) else ptr for a in args]
            vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ptr))).contents
            fn = ctypes.WINFUNCTYPE(ctypes.c_long, ptr, *types)(vtbl[index])
            return fn(obj, *[a if isinstance(a, int) else ctypes.addressof(a) for a in args])

        factory, adapter = ptr(), ptr()
        iid = _GUID("770aae78-f26f-4dba-a829-253c83d1b387")           # IDXGIFactory1
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return ""
        try:
            if call(factory, 7, 0, adapter) != 0:                     # IDXGIFactory::EnumAdapters
                return ""
            try:
                desc = ctypes.create_string_buffer(512)               # DXGI_ADAPTER_DESC starts with WCHAR[128]
                if call(adapter, 8, desc) != 0:                       # IDXGIAdapter::GetDesc
                    return ""
                return desc.raw[:256].decode("utf-16-le").split("\0")[0].strip()
            finally:
                call(adapter, 2)                                      # Release
        finally:
            call(factory, 2)
    except Exception:
        return ""


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return ""


def hardware_id() -> str:
    return f"{gpu_name()} | {cpu_name()}"
