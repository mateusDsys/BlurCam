"""PySide6 control window: preview, presets, effects and virtual camera toggle."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .capture import list_cameras
from .engine import ROOT, EffectParams

cv2.setNumThreads(1)   # small preview images: OpenCV's 16-thread pool only added spin overhead
from .pipeline import Pipeline, PipelineConfig

SETTINGS_PATH = os.path.join(ROOT, "settings.json")
ICON_PATH = os.path.join(ROOT, "assets", "icon.ico")

PRESETS = {
    "1440p 30 fps": (2560, 1440, 30),
    "1080p 60 fps": (1920, 1080, 60),
    "720p 60 fps": (1280, 720, 60),
}
MODELS = {"Qualidade máxima (ResNet50)": "resnet50", "Rápido (MobileNetV3)": "mobilenetv3"}
MODES = {"Desfoque": "blur", "Imagem de fundo": "image", "Cor sólida (chroma)": "color", "Desligado": "off"}
# 288 measured best for upper-body webcam framing (fewest holes/islands); 384/512 help when the whole body is small in frame
QUALITY = {"Recomendada (288)": 288, "Corpo inteiro (384)": 384, "Corpo inteiro longe (512)": 512, "Leve (216)": 216}


def slider(lo=0, hi=100, val=50) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    return s


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BlurCam — desfoque de fundo com IA")
        self.pipeline: Pipeline | None = None
        self._last_shown = None
        self.params = EffectParams()
        self.bg_path: str | None = None
        self.bg_color = (0, 177, 64)

        self.preview = QLabel("Clique em Iniciar")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(800, 450)
        self.preview.setStyleSheet("background:#111;color:#888;font-size:16px")

        # --- source group ---
        self.cam_box = QComboBox()
        self.cam_box.addItems(list_cameras())
        self.preset_box = QComboBox(); self.preset_box.addItems(PRESETS)
        self.model_box = QComboBox(); self.model_box.addItems(MODELS)
        self.vcam_chk = QCheckBox("Enviar para câmera virtual (OBS Virtual Camera)"); self.vcam_chk.setChecked(True)
        self.start_btn = QPushButton("Iniciar"); self.start_btn.clicked.connect(self.toggle)
        src = QFormLayout()
        src.addRow("Câmera", self.cam_box)
        src.addRow("Formato", self.preset_box)
        src.addRow("Modelo de IA", self.model_box)
        src.addRow(self.vcam_chk)
        src.addRow(self.start_btn)
        g_src = QGroupBox("Fonte (aplica ao reiniciar)"); g_src.setLayout(src)

        # --- effect group (live) ---
        self.mode_box = QComboBox(); self.mode_box.addItems(MODES)
        self.blur_sl = slider(val=60)
        self.edge_sl = slider(val=15)
        self.fgr_sl = slider(val=0)
        self.stab_sl = slider(val=50)
        self.wrap_sl = slider(val=30)
        self.bokeh_chk = QCheckBox("Desfoque tipo lente (luzes viram bolinhas de bokeh)")
        self.bokeh_chk.setChecked(True)
        self.mask_chk = QCheckBox("Ver máscara (diagnóstico)")
        self.preview_chk = QCheckBox("Mostrar preview (desligue para economizar recursos)")
        self.preview_chk.setChecked(True)
        self.preview_chk.toggled.connect(self._preview_toggled)
        self.quality_box = QComboBox(); self.quality_box.addItems(QUALITY)
        self.tta_chk = QCheckBox("Recorte reforçado (lê a imagem espelhada também, +3 ms)")
        self.tta_chk.setChecked(True)
        self.mirror_chk = QCheckBox("Espelhar")
        self.img_btn = QPushButton("Escolher imagem..."); self.img_btn.clicked.connect(self.pick_image)
        self.color_btn = QPushButton("Escolher cor..."); self.color_btn.clicked.connect(self.pick_color)
        self.reset_btn = QPushButton("Resetar estado temporal da IA"); self.reset_btn.clicked.connect(
            lambda: self.pipeline and self.pipeline.reset_state())
        fx = QFormLayout()
        fx.addRow("Efeito", self.mode_box)
        fx.addRow("Intensidade do desfoque", self.blur_sl)
        fx.addRow(self.bokeh_chk)
        fx.addRow("Firmeza da borda", self.edge_sl)
        fx.addRow("Remover reflexo de cor na borda", self.fgr_sl)
        fx.addRow("Estabilização da borda", self.stab_sl)
        fx.addRow("Luz do fundo na borda", self.wrap_sl)
        fx.addRow("Resolução interna da IA", self.quality_box)
        fx.addRow(self.img_btn)
        fx.addRow(self.color_btn)
        fx.addRow(self.tta_chk)
        fx.addRow(self.mirror_chk)
        fx.addRow(self.mask_chk)
        fx.addRow(self.preview_chk)
        fx.addRow(self.reset_btn)
        g_fx = QGroupBox("Efeito (ao vivo)"); g_fx.setLayout(fx)

        for w in (self.mode_box, self.quality_box):
            w.currentIndexChanged.connect(self.push_params)
        self.bokeh_chk.toggled.connect(self.push_params)
        for w in (self.blur_sl, self.edge_sl, self.fgr_sl, self.stab_sl, self.wrap_sl):
            w.valueChanged.connect(self.push_params)
        self.mirror_chk.toggled.connect(self.push_params)
        self.tta_chk.toggled.connect(self.push_params)
        self.mask_chk.toggled.connect(self.push_params)

        self.stats_lbl = QLabel("")
        self.stats_lbl.setStyleSheet("font-family:Consolas;font-size:12px")
        self.stats_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.stats_lbl.setWordWrap(True)

        side = QVBoxLayout()
        side.addWidget(g_src); side.addWidget(g_fx); side.addWidget(self.stats_lbl); side.addStretch()
        side_w = QWidget(); side_w.setLayout(side); side_w.setFixedWidth(380)
        root = QHBoxLayout(); root.addWidget(self.preview, 1); root.addWidget(side_w)
        c = QWidget(); c.setLayout(root); self.setCentralWidget(c)

        self.load_settings()
        self.timer = QTimer(self); self.timer.timeout.connect(self.refresh); self.timer.start(33)

    # ---------- settings ----------
    def load_settings(self):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                s = json.load(f)
        except Exception:
            return
        for box, key in ((self.cam_box, "camera"), (self.preset_box, "preset"), (self.model_box, "model"),
                         (self.mode_box, "mode"), (self.quality_box, "quality")):
            if key in s and box.findText(s[key]) >= 0:
                box.setCurrentText(s[key])
        self.blur_sl.setValue(s.get("blur", 60)); self.edge_sl.setValue(s.get("edge", 15))
        self.fgr_sl.setValue(s.get("fgr", 0)); self.mirror_chk.setChecked(s.get("mirror", False))
        self.tta_chk.setChecked(s.get("tta", True))
        self.stab_sl.setValue(s.get("stab", 50))
        self.wrap_sl.setValue(s.get("wrap", 30)); self.bokeh_chk.setChecked(s.get("bokeh", True))
        self.preview_chk.setChecked(s.get("preview", True))
        self.vcam_chk.setChecked(s.get("vcam", True))
        self.bg_path = s.get("bg_path"); self.bg_color = tuple(s.get("bg_color", self.bg_color))

    def save_settings(self):
        s = dict(camera=self.cam_box.currentText(), preset=self.preset_box.currentText(),
                 model=self.model_box.currentText(),
                 mode=self.mode_box.currentText(), quality=self.quality_box.currentText(),
                 blur=self.blur_sl.value(), edge=self.edge_sl.value(), fgr=self.fgr_sl.value(), stab=self.stab_sl.value(),
                 wrap=self.wrap_sl.value(), bokeh=self.bokeh_chk.isChecked(),
                 preview=self.preview_chk.isChecked(),
                 mirror=self.mirror_chk.isChecked(), tta=self.tta_chk.isChecked(), vcam=self.vcam_chk.isChecked(),
                 bg_path=self.bg_path, bg_color=list(self.bg_color))
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)

    # ---------- actions ----------
    def current_params(self) -> EffectParams:
        return EffectParams(
            mode=MODES[self.mode_box.currentText()],
            blur_strength=self.blur_sl.value() / 100,
            edge_tightness=self.edge_sl.value() / 100,
            use_fgr=self.fgr_sl.value() / 100,
            internal_short_side=QUALITY[self.quality_box.currentText()],
            stabilize=self.stab_sl.value() / 100,
            light_wrap=self.wrap_sl.value() / 100,
            bokeh=self.bokeh_chk.isChecked(),
            mask_view=self.mask_chk.isChecked(),
            mirror=self.mirror_chk.isChecked(),
            tta=self.tta_chk.isChecked(),
        )

    def push_params(self, *_):
        self.params = self.current_params()
        if self.pipeline:
            self.pipeline.set_params(self.params)

    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Imagem de fundo", "", "Imagens (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self.bg_path = path
            self.mode_box.setCurrentText("Imagem de fundo")
            if self.pipeline:
                self.pipeline.set_background(path)

    def pick_color(self):
        b, g, r = self.bg_color
        c = QColorDialog.getColor(QColor(r, g, b), self, "Cor de fundo")
        if c.isValid():
            self.bg_color = (c.blue(), c.green(), c.red())
            self.mode_box.setCurrentText("Cor sólida (chroma)")
            if self.pipeline:
                self.pipeline.set_color(self.bg_color)

    def toggle(self):
        if self.pipeline:
            self.stop()
        else:
            self.start()

    def start(self):
        w, h, fps = PRESETS[self.preset_box.currentText()]
        cfg = PipelineConfig(camera_index=self.cam_box.currentIndex(), width=w, height=h, fps=fps,
                             model=MODELS[self.model_box.currentText()],
                             virtual_cam=self.vcam_chk.isChecked())
        self.pipeline = Pipeline(cfg, self.current_params())
        self.pipeline.set_background(self.bg_path)
        self.pipeline.set_color(self.bg_color)
        self.pipeline.start()
        self.start_btn.setText("Parar")
        self.save_settings()

    def stop(self):
        if self.pipeline:
            self.pipeline.stop()
            self.pipeline.join(timeout=3)
            self.pipeline = None
        self.start_btn.setText("Iniciar")

    def refresh(self):
        p = self.pipeline
        if not p:
            return
        s = p.stats
        if s.status == "erro":
            self.stats_lbl.setText(f"ERRO: {s.error}")
            self.stop()
            return
        self.stats_lbl.setText(
            f"Status: {s.status}\nGPU: {s.provider}\nCâmera: {s.resolution}\n"
            f"FPS câmera/saída: {s.cam_fps:.1f} / {s.out_fps:.1f}\n"
            f"IA+composição: {s.gpu_ms:.1f} ms\nLatência (captura→saída): {s.latency_ms:.1f} ms\n"
            f"Câmera virtual: {s.vcam or '-'}")
        if not self._preview_active():
            return   # no NV12->RGB conversion, scaling or drawing: the virtual camera keeps receiving frames
        nv12 = p.latest_preview()
        if nv12 is None or nv12 is self._last_shown:
            return
        self._last_shown = nv12
        # shrink the NV12 planes first, then convert only the small image (converting the full 1440p frame
        # and shrinking it afterwards cost about one CPU core)
        lw, lh = self.preview.width(), self.preview.height()
        fh, fw = nv12.shape[0] * 2 // 3, nv12.shape[1]
        scale = min(lw / fw, lh / fh)
        pw, ph = max(2, int(fw * scale) & ~1), max(2, int(fh * scale) & ~1)
        y = cv2.resize(nv12[:fh], (pw, ph), interpolation=cv2.INTER_AREA)
        uv = cv2.resize(nv12[fh:].reshape(fh // 2, fw // 2, 2), (pw // 2, ph // 2), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(np.vstack([y, uv.reshape(ph // 2, pw)]), cv2.COLOR_YUV2RGB_NV12)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        self.preview.setPixmap(QPixmap.fromImage(img.copy()))

    # ---------- preview on/off (like NVIDIA Broadcast) ----------
    def _preview_active(self) -> bool:
        return self.preview_chk.isChecked() and not self.isMinimized()

    def _show_preview_placeholder(self):
        self._last_shown = None
        self.preview.clear()
        self.preview.setText("Preview desligada\n\nA câmera virtual continua recebendo a imagem normalmente.")

    def _preview_toggled(self, on: bool):
        if not on:
            self._show_preview_placeholder()
        elif not self.pipeline:
            self.preview.setText("Clique em Iniciar")

    def changeEvent(self, e):
        # minimised: pause the preview and slow the UI timer down; processing is not affected
        if e.type() == QEvent.WindowStateChange:
            self.timer.setInterval(500 if self.isMinimized() else 33)
        super().changeEvent(e)

    def closeEvent(self, e):
        self.save_settings()
        self.stop()
        super().closeEvent(e)


def main():
    if sys.platform == "win32":
        # own taskbar identity, so Windows shows the BlurCam icon instead of python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BlurCam.App")
    app = QApplication(sys.argv)
    app.setApplicationName("BlurCam")
    app.setWindowIcon(QIcon(ICON_PATH))
    w = MainWindow()
    w.resize(1280, 760)
    w.show()
    sys.exit(app.exec())
