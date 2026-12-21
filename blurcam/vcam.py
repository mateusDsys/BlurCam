"""Virtual camera output. Uses the OBS Virtual Camera driver (installed with OBS Studio) through pyvirtualcam."""
from __future__ import annotations

import numpy as np
import pyvirtualcam


class VirtualCam:
    def __init__(self, width: int, height: int, fps: float):
        # NV12 is the driver's native format: frames produced on the GPU go straight through (~0.3 ms)
        self.cam = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.NV12, backend="obs")
        self.device = self.cam.device

    def send(self, frame_nv12: np.ndarray) -> None:
        self.cam.send(frame_nv12)

    def close(self) -> None:
        self.cam.close()
