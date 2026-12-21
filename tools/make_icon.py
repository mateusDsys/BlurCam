"""Draws the BlurCam icon (sharp silhouette over a blurred bokeh background) and writes assets/icon.ico + icon.png."""
import os
import struct
import sys

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 256.0

    # rounded tile with a deep blue -> violet gradient
    tile = QPainterPath()
    tile.addRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 52 * s, 52 * s)
    g = QLinearGradient(0, 0, size, size)
    g.setColorAt(0.0, QColor("#1b2a6b"))
    g.setColorAt(1.0, QColor("#6a2bb8"))
    p.fillPath(tile, g)
    p.setClipPath(tile)

    # soft bokeh circles = "blurred background"
    for cx, cy, r, col in ((62, 70, 46, "#38bdf8"), (196, 64, 38, "#f472b6"), (206, 170, 52, "#a78bfa"),
                           (44, 182, 34, "#22d3ee")):
        rg = QRadialGradient(QPointF(cx * s, cy * s), r * s)
        c = QColor(col); c.setAlpha(170)
        c2 = QColor(col); c2.setAlpha(0)
        rg.setColorAt(0.0, c); rg.setColorAt(1.0, c2)
        p.setPen(Qt.NoPen); p.setBrush(QBrush(rg))
        p.drawEllipse(QPointF(cx * s, cy * s), r * s, r * s)

    # crisp person silhouette (head + shoulders) = the cutout
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(QPointF(128 * s, 104 * s), 38 * s, 38 * s)
    body = QPainterPath()
    body.moveTo(52 * s, 256 * s)
    body.cubicTo(52 * s, 180 * s, 88 * s, 150 * s, 128 * s, 150 * s)
    body.cubicTo(168 * s, 150 * s, 204 * s, 180 * s, 204 * s, 256 * s)
    body.closeSubpath()
    p.drawPath(body)

    # thin outline to make the "cut" read at small sizes
    p.setClipping(False)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 60), max(1.0, 3 * s)))
    p.drawPath(tile)
    p.end()
    return img


def png_bytes(img: QImage) -> bytes:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(ba)


def write_ico(path: str, sizes=(16, 24, 32, 48, 64, 128, 256)) -> None:
    blobs = [(sz, png_bytes(draw(sz))) for sz in sizes]
    header = struct.pack("<HHH", 0, 1, len(blobs))
    offset = 6 + 16 * len(blobs)
    entries, data = b"", b""
    for sz, b in blobs:
        dim = 0 if sz >= 256 else sz
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(b), offset + len(data))
        data += b
    with open(path, "wb") as f:
        f.write(header + entries + data)


if __name__ == "__main__":
    app = QGuiApplication(sys.argv)
    os.makedirs(OUT, exist_ok=True)
    write_ico(os.path.join(OUT, "icon.ico"))
    draw(256).save(os.path.join(OUT, "icon.png"))
    print("ok:", os.listdir(OUT))
