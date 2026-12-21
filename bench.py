"""Benchmark the fused graph on the GPU without a camera (synthetic frames, nothing is saved).

usage:  .venv\\Scripts\\python bench.py
"""
import time

import numpy as np
import onnxruntime as ort

from blurcam.capture import bgr_to_nv12
from blurcam.engine import EffectParams, MattingEngine

print("onnxruntime", ort.__version__, ort.get_available_providers())

for model in ("mobilenetv3", "resnet50"):
    eng = MattingEngine(model)
    print(f"\n== {model}  provider={eng.provider}  load={eng.load_ms:.0f} ms")
    for (w, h) in ((2560, 1440), (1920, 1080)):
        frame = bgr_to_nv12(np.random.randint(0, 255, (h, w, 3), np.uint8))
        bg = np.full((h, w, 3), (200, 120, 40), np.uint8)
        for side in (288, 384, 512):
            p = EffectParams(mode="image", internal_short_side=side)
            eng.reset()
            for _ in range(5):
                eng.run(frame, bg, p)
            n = 60
            t = time.perf_counter()
            for _ in range(n):
                out = eng.run(frame, bg, p)
            ms = (time.perf_counter() - t) / n * 1000
            print(f"  {w}x{h} interna {side}: {ms:6.2f} ms/quadro  ({1000/ms:5.0f} fps máx)")
