"""Objective cutout-quality comparison on a live camera sequence (frames stay in RAM, nothing is saved).

Metrics per configuration, on the same recorded frames:
  holes    - pixels inside the silhouette wrongly cut out (failures inside the body)
  islands  - background pixels wrongly kept (blobs not connected to the person)
  flicker  - mean frame-to-frame alpha change in the edge band (shimmer); lower is steadier
"""
import sys
import time

import cv2
import numpy as np

from blurcam.capture import Camera
from blurcam.engine import EffectParams, MattingEngine

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
W, H = 2560, 1440

cam = Camera(0, W, H, 30)
cam.start()
frames, seq = [], 0
time.sleep(1.0)  # let auto-exposure settle
while len(frames) < N:
    got = cam.wait_frame(seq)
    if got:
        f, _, seq = got
        frames.append(f.copy())
cam.stop()
print(f"{len(frames)} quadros {frames[0].shape[1]}x{frames[0].shape[0]} capturados (só na memória)")


def alpha_seq(model, side, stabilize, tta=False, edge=0.2):
    eng = MattingEngine(model, tta=tta)
    p = EffectParams(mode="blur", internal_short_side=side, edge_tightness=edge, stabilize=stabilize,
                     mask_view=True)
    out = []
    for f in frames:
        nv = eng.run(f, None, p)
        y = nv[:H].astype(np.float32)
        out.append(np.clip((y - 16.0) / 219.0, 0, 1))
    return out


def metrics(alphas):
    holes = islands = semi = total = 0.0
    flick = []
    for i, a in enumerate(alphas[10:], 10):          # skip recurrent warm-up
        semi += float(((a > 0.1) & (a < 0.9)).sum())
        m = (a > 0.5).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            islands += float((m.sum() - stats[big, cv2.CC_STAT_AREA]))
            main = (lab == big).astype(np.uint8)
        else:
            main = m
        inv = (1 - main).astype(np.uint8)
        n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
        holes += float(sum(stats2[k, cv2.CC_STAT_AREA] for k in range(1, n2) if k not in border))
        prev = alphas[i - 1]
        total += float(np.abs(a - prev).sum())
        band = ((a > 0.02) & (a < 0.98)) | ((prev > 0.02) & (prev < 0.98))
        if band.any():
            flick.append(float(np.abs(a - prev)[band].mean()))
    k = len(alphas) - 10
    return holes / k, islands / k, semi / k, float(np.mean(flick)) if flick else 0.0, total / k


# (model, internal size, stabiliser, flip TTA, edge tightness)
configs = [("resnet50", 288, 0.3, True, 0.16), ("resnet50", 384, 0.3, True, 0.16), ("resnet50", 512, 0.3, True, 0.16)]
print(f"{'config':40s} {'buracos px':>11s} {'ilhas px':>10s} {'semitransp px':>14s} {'piscada borda':>14s} {'ms/quadro':>10s}")
for model, side, stab, tta, edge in configs:
    t0 = time.perf_counter()
    al = alpha_seq(model, side, stab, tta, edge)
    ms = (time.perf_counter() - t0) / len(al) * 1000
    if float(np.mean([x.mean() for x in al])) < 0.02:
        print("sem pessoa na frente da câmera durante a captura"); break
    h, i, sm, fl, tot = metrics(al)
    label = f"{model} {side} estab {stab} borda {edge}" + (" + reforçado" if tta else "")
    print(f"{label:40s} {h:11.0f} {i:10.0f} {sm:14.0f} {fl:14.4f} {ms:10.1f}", flush=True)
