"""Headless camera test: runs the real pipeline for a few seconds per preset and prints the stats."""
import sys
import time

from blurcam.engine import EffectParams
from blurcam.pipeline import Pipeline, PipelineConfig

vcam = "--vcam" in sys.argv
for (w, h, fps) in ((1920, 1080, 60), (2560, 1440, 30)):
    for model in ("mobilenetv3", "resnet50"):
        p = Pipeline(PipelineConfig(width=w, height=h, fps=fps, model=model, virtual_cam=vcam), EffectParams(mode="blur"))
        p.start()
        t = time.time()
        while time.time() - t < 25 and p.stats.status not in ("rodando", "erro"):
            time.sleep(0.1)
        time.sleep(4)
        s = p.stats
        print(f"{w}x{h}@{fps} {model:11s} | {s.status} {s.error} | cam {s.resolution} | "
              f"fps cam/out {s.cam_fps:.1f}/{s.out_fps:.1f} | gpu {s.gpu_ms:.1f} ms | lat {s.latency_ms:.1f} ms | vcam {s.vcam}")
        p.stop(); p.join(5)
