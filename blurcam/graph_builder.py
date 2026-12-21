"""
Builds a single "fused" ONNX graph around Robust Video Matting (RVM):

    frame (uint8 BGR, HxW) ──► pre-process ──► RVM ──► alpha refine ──► composite ──► out (uint8 BGR)
                                                   └─► masked background blur ─┘

Everything (colour conversion, normalisation, matting, blur and blending) runs on
the GPU inside one DirectML session, so per frame the CPU only uploads the raw
camera frame and downloads the finished frame. No float math on the CPU.

The background blur is a *normalised (masked) convolution*: the person is removed
from the image before blurring (blur(src*(1-a)) / blur(1-a)), so the subject's
colours do not bleed into the blurred background as a halo around the silhouette.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PREFIX = "bc_"


def _gauss_1d(sigma: float, radius: int) -> np.ndarray:
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def build_fused_model(rvm_path: str, out_path: str, pool: int = 4, sigma: float = 3.0, tta: bool = False) -> str:
    model = onnx.load(rvm_path)
    g = model.graph
    opset = max(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset < 11:
        raise RuntimeError(f"RVM model opset {opset} < 11 is not supported")

    src_in = next(i for i in g.input if i.name == "src")
    T = src_in.type.tensor_type.elem_type
    npT = np.float16 if T == TensorProto.FLOAT16 else np.float32
    g.input.remove(src_in)

    nodes: list = []
    inits: list = []
    counter = [0]

    def name(tag: str) -> str:
        counter[0] += 1
        return f"{PREFIX}{tag}_{counter[0]}"

    def const(arr, tag="c") -> str:
        n = name(tag)
        inits.append(numpy_helper.from_array(np.asarray(arr), n))
        return n

    def op(op_type: str, inputs: list, out: str | None = None, **attrs) -> str:
        out = out or name(op_type.lower())
        nodes.append(helper.make_node(op_type, inputs, [out], name=out + "_node", **attrs))
        return out

    one = const(np.array([1.0], npT), "one")
    c255 = const(np.array([255.0], npT), "c255")

    # ---------- inputs ----------
    dims = [1, "H", "W", 3]
    new_inputs = [
        helper.make_tensor_value_info("frame", TensorProto.UINT8, ["H*3/2", "W"]),   # NV12, full-range BT.601
        helper.make_tensor_value_info("mirror", T, [1]),                          # 1 = mirror the camera image
        helper.make_tensor_value_info("bg_image", TensorProto.UINT8, dims),
        helper.make_tensor_value_info("alpha_lo", T, [1]),
        helper.make_tensor_value_info("alpha_inv_range", T, [1]),
        helper.make_tensor_value_info("bg_mix", T, [1]),       # 1 = blur, 0 = image
        helper.make_tensor_value_info("fgr_mix", T, [1]),      # 0 = camera pixels, 1 = RVM foreground
        helper.make_tensor_value_info("blur_scales", TensorProto.FLOAT, [4]),  # [1,1,s,s], s in (0,1]
        helper.make_tensor_value_info("alpha_prev", T, [1, 1, "H", "W"]),  # stabiliser state (kept on GPU)
        helper.make_tensor_value_info("stab_strength", T, [1]),  # 0 = off .. ~0.8 = strong
        helper.make_tensor_value_info("mask_view", T, [1]),      # 1 = show alpha as greyscale (diagnostics)
        helper.make_tensor_value_info("bokeh", T, [1]),          # 0 = gaussian blur, 1 = lens (disc) blur
        helper.make_tensor_value_info("wrap_strength", T, [1]),  # light wrap: background light on the edge
    ]
    rgb_idx = const(np.array([2, 1, 0], np.int64), "bgr2rgb")

    def to_rgb01(x_u8: str, out: str | None = None) -> str:
        f = op("Cast", [x_u8], to=T)
        t = op("Transpose", [f], perm=[0, 3, 1, 2])
        rgb = op("Gather", [t, rgb_idx], axis=1)
        return op("Div", [rgb, c255], out)

    def flip_w(x: str) -> str:              # mirror along the width axis
        return op("Slice", [x, const(np.array([-1], np.int64)), const(np.array([-(2 ** 62)], np.int64)),
                            const(np.array([3], np.int64)), const(np.array([-1], np.int64))])

    # ---------- camera NV12 -> RGB on the GPU ----------
    # Media Foundation hands over the MJPEG decoder output (NV12, JPEG full range) untouched,
    # so the CPU never converts colours.
    i64 = lambda *v: const(np.array(v, np.int64))
    fshape = op("Shape", ["frame"])
    HN = op("Slice", [fshape, i64(0), i64(1), i64(0)])
    Wd = op("Slice", [fshape, i64(1), i64(2), i64(0)])
    Hh = op("Div", [HN, i64(3)])                                          # H/2
    Hf = op("Mul", [Hh, i64(2)])                                          # H
    fr = op("Cast", ["frame"], to=T)
    Yp = op("Reshape", [op("Slice", [fr, i64(0), Hf, i64(0)]),
                        op("Concat", [i64(1, 1), Hf, Wd], axis=0)])                    # [1,1,H,W]
    uv = op("Reshape", [op("Slice", [fr, Hf, HN, i64(0)]),
                        op("Concat", [Hh, op("Div", [Wd, i64(2)]), i64(2)], axis=0)])   # [H/2,W/2,2]
    uv = op("Unsqueeze", [op("Transpose", [uv], perm=[2, 0, 1])], axes=[0])            # [1,2,H/2,W/2]
    uv = op("Resize", [uv, const(np.array([], np.float32)), const(np.array([], np.float32)),
                       op("Concat", [i64(1, 2), Hf, Wd], axis=0)],
            mode="linear", coordinate_transformation_mode="half_pixel")
    yuv = op("Concat", [Yp, uv], axis=1)
    m_rgb = np.array([[1.0, 0.0, 1.402], [1.0, -0.344136, -0.714136], [1.0, 1.772, 0.0]]) / 255.0
    b_rgb = -128.0 * np.array([1.402, -0.344136 - 0.714136, 1.772]) / 255.0
    cam = op("Conv", [yuv, const(m_rgb.reshape(3, 3, 1, 1).astype(npT), "yuv2rgb"),
                      const(b_rgb.astype(npT), "yuv2rgb_b")], kernel_shape=[1, 1])
    cam = op("Clip", [cam, const(np.array(0.0, npT)), const(np.array(1.0, npT))])
    cam = op("Add", [cam, op("Mul", ["mirror", op("Sub", [flip_w(cam), cam])])])

    if tta:
        # flip test-time augmentation: RVM sees the frame and its mirror image as a batch of 2
        # (each with its own recurrent state); the two mattes are averaged after un-mirroring
        src = cam
        op("Concat", [src, flip_w(src)], "src", axis=0)
    else:
        src = op("Identity", [cam], "src")  # feeds RVM's original "src" consumers
    n_pre = len(nodes)                      # these must run before the RVM nodes
    bgimg = to_rgb01("bg_image")

    # ---------- temporal edge stabiliser ----------
    # Motion-adaptive EMA on alpha: small frame-to-frame changes (sensor noise, edge shimmer) are
    # smoothed, large changes (real movement) pass through immediately, so it does not ghost.
    a, fgr = "pha", "fgr"
    if tta:
        def avg2(t: str) -> str:
            b0 = op("Slice", [t, const(np.array([0], np.int64)), const(np.array([1], np.int64)),
                              const(np.array([0], np.int64))])
            b1 = op("Slice", [t, const(np.array([1], np.int64)), const(np.array([2], np.int64)),
                              const(np.array([0], np.int64))])
            return op("Mul", [op("Add", [b0, flip_w(b1)]), const(np.array([0.5], npT))])
        a, fgr = avg2("pha"), avg2("fgr")
    diff = op("Abs", [op("Sub", [a, "alpha_prev"])])
    w = op("Sub", [one, op("Mul", [diff, const(np.array([1.0 / 0.12], npT), "inv_thr")])])
    w = op("Clip", [w, const(np.array(0.0, npT)), const(np.array(1.0, npT))])
    w = op("Mul", [w, "stab_strength"])
    pha_s = op("Add", [a, op("Mul", [w, op("Sub", ["alpha_prev", a])])], "alpha_state")

    # ---------- alpha refinement (edge tightness) ----------
    a = op("Sub", [pha_s, "alpha_lo"])
    a = op("Mul", [a, "alpha_inv_range"])
    a = op("Clip", [a, const(np.array(0.0, npT)), const(np.array(1.0, npT))])

    inv = op("Sub", [one, a])

    # ---------- masked blur at low resolution ----------
    # Lens look: blur in a gamma-expanded space so bright spots bloom into discs (like a real lens),
    # and a disc kernel instead of a gaussian. bokeh=0 -> gamma 1 + gaussian = the classic blur.
    gam = op("Add", [one, op("Mul", ["bokeh", const(np.array([1.2], npT))])])
    lin = op("Pow", [src, gam])
    stack = op("Concat", [op("Mul", [lin, inv]), inv, lin], axis=1)   # 7 channels
    small = op("AveragePool", [stack], kernel_shape=[pool, pool], strides=[pool, pool])

    radius = int(np.ceil(sigma * 3))
    k = _gauss_1d(sigma, radius).astype(npT)
    C = 7
    wh = const(np.tile(k.reshape(1, 1, 1, -1), (C, 1, 1, 1)), "gauss_h")
    wv = const(np.tile(k.reshape(1, 1, -1, 1), (C, 1, 1, 1)), "gauss_v")

    def gauss(x: str) -> str:
        x = op("Conv", [x, wh], group=C, pads=[0, radius, 0, radius], kernel_shape=[1, 2 * radius + 1])
        return op("Conv", [x, wv], group=C, pads=[radius, 0, radius, 0], kernel_shape=[2 * radius + 1, 1])

    empty_f = const(np.array([], np.float32), "empty")
    resize_attrs = dict(mode="linear", coordinate_transformation_mode="half_pixel")

    b = gauss(small)                                                    # anti-alias before runtime downscale
    b = op("Resize", [b, empty_f, "blur_scales"], **resize_attrs)       # runtime blur strength
    rd = 5                                                              # disc radius at the reduced size
    yy, xx = np.mgrid[-rd:rd + 1, -rd:rd + 1]
    disc = np.clip(rd + 0.5 - np.sqrt(xx * xx + yy * yy), 0.0, 1.0)     # anti-aliased disc
    disc = (disc / disc.sum()).astype(npT)
    wd = const(np.tile(disc.reshape(1, 1, 2 * rd + 1, 2 * rd + 1), (C, 1, 1, 1)), "disc")
    b_g = gauss(b)
    b_d = op("Conv", [b, wd], group=C, pads=[rd, rd, rd, rd], kernel_shape=[2 * rd + 1, 2 * rd + 1])
    b = op("Add", [b_g, op("Mul", ["bokeh", op("Sub", [b_d, b_g])])])

    s0, s3, s4, s7 = (const(np.array([v], np.int64)) for v in (0, 3, 4, 7))
    ax1 = const(np.array([1], np.int64))
    N = op("Slice", [b, s0, s3, ax1])
    D = op("Slice", [b, s3, s4, ax1])
    S = op("Slice", [b, s4, s7, ax1])
    eps = const(np.array([1e-3], npT), "eps")
    bg_small = op("Div", [op("Add", [N, op("Mul", [S, eps])]), op("Add", [D, eps])])
    bg_small = op("Pow", [op("Relu", [bg_small]), op("Reciprocal", [gam])])   # back from gamma space

    full_size = op("Shape", [src])
    bg_blur = op("Resize", [bg_small, empty_f, empty_f, full_size], **resize_attrs)

    # ---------- composite ----------
    bg = op("Add", [bgimg, op("Mul", ["bg_mix", op("Sub", [bg_blur, bgimg])])])
    fg = op("Add", [src, op("Mul", ["fgr_mix", op("Sub", [fgr, src])])])
    out = op("Add", [bg, op("Mul", [a, op("Sub", [fg, bg])])])

    # ---------- light wrap ----------
    # A real camera mixes some background light into the subject's outline. Without it the person looks
    # cut out and pasted on. Just inside the edge (a high, blurred alpha lower) the blurred background is
    # blended in, so the outline takes the colour of the new background.
    def gauss1(x: str, ch: int, sg: float) -> str:
        r1 = int(np.ceil(sg * 3))
        k1 = _gauss_1d(sg, r1).astype(npT)
        h1 = const(np.tile(k1.reshape(1, 1, 1, -1), (ch, 1, 1, 1)))
        v1 = const(np.tile(k1.reshape(1, 1, -1, 1), (ch, 1, 1, 1)))
        x = op("Conv", [x, h1], group=ch, pads=[0, r1, 0, r1], kernel_shape=[1, 2 * r1 + 1])
        return op("Conv", [x, v1], group=ch, pads=[r1, 0, r1, 0], kernel_shape=[2 * r1 + 1, 1])

    a8 = op("AveragePool", [a], kernel_shape=[8, 8], strides=[8, 8])
    a_blur = op("Resize", [gauss1(a8, 1, 2.5), empty_f, empty_f, op("Shape", [a])], **resize_attrs)
    bg8 = op("AveragePool", [bg], kernel_shape=[8, 8], strides=[8, 8])
    bg_w = op("Resize", [gauss1(bg8, 3, 2.0), empty_f, empty_f, full_size], **resize_attrs)
    wrap = op("Mul", [op("Mul", [a, op("Sub", [one, a_blur])]),
                      op("Mul", ["wrap_strength", const(np.array([2.0], npT))])])
    wrap = op("Clip", [wrap, const(np.array(0.0, npT)), const(np.array(1.0, npT))])
    out = op("Add", [out, op("Mul", [wrap, op("Sub", [bg_w, out])])])
    out = op("Add", [out, op("Mul", ["mask_view", op("Sub", [a, out])])])   # mask view: alpha as greyscale

    # ---------- RGB -> NV12 (BT.601 limited range) on the GPU ----------
    # The virtual camera driver consumes NV12; converting here saves ~8-12 ms of CPU per frame
    # and halves the GPU->CPU download (1.5 bytes/pixel instead of 3).
    m = np.array([[65.481, 128.553, 24.966],
                  [-37.797, -74.203, 112.0],
                  [112.0, -93.786, -18.214]], np.float64)
    yuv = op("Conv", [out, const(m.reshape(3, 3, 1, 1).astype(npT), "rgb2yuv"),
                      const(np.array([16.5, 128.5, 128.5], npT), "yuv_bias")], kernel_shape=[1, 1])
    Y = op("Slice", [yuv, s0, const(np.array([1], np.int64)), ax1])
    UV = op("Slice", [yuv, const(np.array([1], np.int64)), s3, ax1])
    UV = op("AveragePool", [UV], kernel_shape=[2, 2], strides=[2, 2])
    width = op("Gather", [full_size, const(np.array([3], np.int64))], axis=0)
    rows_shape = op("Concat", [const(np.array([-1], np.int64)), width], axis=0)
    Y2 = op("Reshape", [Y, rows_shape])                                          # [H, W]
    UV2 = op("Reshape", [op("Transpose", [UV], perm=[0, 2, 3, 1]), rows_shape])  # [H/2, W] interleaved UV
    nv = op("Concat", [Y2, UV2], axis=0)
    nv = op("Clip", [nv, const(np.array(0.0, npT)), const(np.array(255.0, npT))])
    op("Cast", [nv], "out_nv12", to=TensorProto.UINT8)

    # ---------- wire into graph ----------
    for i, vi in enumerate(new_inputs):
        g.input.insert(i, vi)
    rvm_nodes = list(g.node)
    del g.node[:]
    g.node.extend(nodes[:n_pre] + rvm_nodes + nodes[n_pre:])
    g.initializer.extend(inits)

    keep = [o_ for o_ in g.output if o_.name not in ("fgr", "pha")]
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("out_nv12", TensorProto.UINT8, ["H*3/2", "W"]))
    g.output.extend(keep)
    g.output.append(helper.make_tensor_value_info("alpha_state", T, [1, 1, "H", "W"]))

    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    return out_path


if __name__ == "__main__":
    import sys
    print(build_fused_model(sys.argv[1], sys.argv[2]))
