"""PySide6 control window: preview, presets, effects and virtual camera toggle."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QColorDialog, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .autotune import AutoTuner, Candidate, gpu_name, hardware_id
from .capture import list_cameras
from .engine import ROOT, EffectParams
from .theme import (
    BokehSlider, Choice, EffectTile, IgnoreWheel, Level, Section, Stage, StatusDot, Switch, apply_theme, segment,
)

cv2.setNumThreads(1)   # small preview images: OpenCV's 16-thread pool only added spin overhead
from .pipeline import Pipeline, PipelineConfig

SETTINGS_PATH = os.path.join(ROOT, "settings.json")
ICON_PATH = os.path.join(ROOT, "assets", "icon.ico")

PRESETS = {
    "1440p 30 fps": (2560, 1440, 30),
    "1080p 60 fps": (1920, 1080, 60),
    "1080p 30 fps": (1920, 1080, 30),
    "720p 60 fps": (1280, 720, 60),
    "720p 30 fps": (1280, 720, 30),
    "540p 30 fps": (960, 540, 30),
    "360p 30 fps": (640, 360, 30),
}
TILES = {"blur": "Desfoque", "image": "Imagem", "color": "Cor sólida", "off": "Desligado"}
CUSTOM = "Personalizado"
SIMPLE, ADVANCED = "Simples", "Avançado"
READY = ("Câmera desligada", "Clique em Iniciar para ligar.")
MODELS = {"Qualidade máxima (ResNet50)": "resnet50", "Rápido (MobileNetV3)": "mobilenetv3"}
MODES = {"Desfoque": "blur", "Imagem de fundo": "image", "Cor sólida (chroma)": "color", "Desligado": "off"}
# 288 measured best for upper-body webcam framing (fewest holes/islands); 384/512 help when the whole body is small in frame
QUALITY = {"Recomendada (288)": 288, "Corpo inteiro (384)": 384, "Corpo inteiro longe (512)": 512, "Leve (216)": 216}


def slider(lo=0, hi=100, val=50) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def spin(lo: int, hi: int, val: int, step: int = 1, suffix: str = "") -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(val)
    s.setSuffix(suffix)
    s.setButtonSymbols(QAbstractSpinBox.NoButtons)
    return s


def key_of(options: dict, value) -> str:
    return next(k for k, v in options.items() if v == value)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BlurCam — desfoque de fundo com IA")
        self.pipeline: Pipeline | None = None
        self._last_shown = None
        self.params = EffectParams()
        self.bg_path: str | None = None
        self.bg_color = (0, 177, 64)
        self.tuner: AutoTuner | None = None
        # hardware the current settings were measured on; None = chosen by the user, "" = still to be measured
        self.tuned_for: str | None = ""

        self.start_after_tuning = False
        self.preview = Stage(); self.preview.say(*READY)
        self.preview.setMinimumSize(560, 315)

        # --- always visible: what a call needs ---
        title = QLabel("BlurCam"); title.setObjectName("title")
        self.ui_box = Choice([segment(SIMPLE), segment(ADVANCED)], columns=2)
        self.ui_box.setToolTip("F7 alterna entre os modos")
        self.ui_box.changed.connect(self._show_ui)
        QShortcut(QKeySequence("F7"), self, activated=lambda: self.ui_box.setCurrentText(
            SIMPLE if self.ui_box.currentText() == ADVANCED else ADVANCED))
        self.cam_box = QComboBox(); self.cam_box.addItems(list_cameras())
        self.cam_box.setAccessibleName("Câmera")
        self.mode_box = Choice([EffectTile(k, TILES[m], m) for k, m in MODES.items()], columns=2, spacing=6)
        self.image_tile = self.mode_box.buttons[key_of(MODES, "image")]
        self.color_tile = self.mode_box.buttons[key_of(MODES, "color")]
        self.image_tile.clicked.connect(lambda: self.bg_path or self.pick_image())
        self.blur_sl = BokehSlider(60)
        self.blur_row = Level("Intensidade", self.blur_sl)
        self.img_btn = QPushButton("Escolher imagem..."); self.img_btn.clicked.connect(self.pick_image)
        self.color_btn = QPushButton("Escolher cor..."); self.color_btn.clicked.connect(self.pick_color)
        self.start_btn = QPushButton("Iniciar"); self.start_btn.setObjectName("start")
        self.start_btn.clicked.connect(self.toggle)
        self.tune_btn = QPushButton("Detectar melhor configuração"); self.tune_btn.clicked.connect(self.start_tuning)
        self.status_dot = StatusDot()
        self.status_lbl = QLabel(""); self.status_lbl.setWordWrap(True)

        # --- advanced settings ---
        self.preset_box = QComboBox(); self.preset_box.addItems([*PRESETS, CUSTOM])
        self.custom_w = spin(320, 3840, 1280, 16)
        self.custom_h = spin(240, 2160, 720, 8)
        self.custom_fps = spin(5, 120, 30, 5, " fps")
        self.custom_row = QWidget()
        row = QHBoxLayout(self.custom_row); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.custom_w, 1); row.addWidget(QLabel("x")); row.addWidget(self.custom_h, 1)
        row.addWidget(self.custom_fps, 1)
        self.model_box = QComboBox(); self.model_box.addItems(MODELS)
        self.quality_box = QComboBox(); self.quality_box.addItems(QUALITY)
        self.vcam_chk = Switch("Enviar para a câmera virtual", True, "Usa a OBS Virtual Camera, instalada com o OBS Studio")
        self.autostart_chk = Switch("Ligar a câmera ao abrir", True)
        self.mirror_chk = Switch("Espelhar a imagem")
        self.tta_chk = Switch("Recorte reforçado", True,
                              "A IA também lê a imagem espelhada: menos buracos e tremor na borda, mas usa mais GPU")
        self.edge_sl = slider(val=15)
        self.fgr_sl = slider(val=0)
        self.stab_sl = slider(val=50)
        self.wrap_sl = slider(val=30)
        self.bokeh_chk = Switch("Desfoque tipo lente", True, "As luzes do fundo viram bolinhas")
        self.mask_chk = Switch("Ver máscara", tip="Mostra o recorte em preto e branco")
        self.preview_chk = Switch("Mostrar prévia", True, "Desligue para poupar o PC. A câmera virtual continua funcionando")
        self.preview_chk.toggled.connect(self._preview_toggled)
        self.reset_btn = QPushButton("Reiniciar o recorte"); self.reset_btn.clicked.connect(
            lambda: self.pipeline and self.pipeline.reset_state())
        self.reset_btn.setToolTip("Apaga a memória da IA, por exemplo depois de mudar a câmera de lugar")
        self.stats_lbl = QLabel("Clique em Iniciar para ver as medições."); self.stats_lbl.setObjectName("muted")
        self.stats_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.stats_lbl.setWordWrap(True)

        self.advanced = QWidget()
        sections = QVBoxLayout(self.advanced); sections.setContentsMargins(0, 8, 0, 0); sections.setSpacing(8)

        def section(name: str, *rows, opened: bool = False) -> QFormLayout:
            page = QWidget(); form = QFormLayout(page)
            form.setContentsMargins(0, 0, 0, 10); form.setVerticalSpacing(8)
            form.setRowWrapPolicy(QFormLayout.WrapAllRows)
            for r in rows:
                form.addRow(*r) if isinstance(r, tuple) else form.addRow(r)
            sections.addWidget(Section(name, page, opened))
            return form

        self.src_form = section("Vídeo", ("Formato", self.preset_box), ("Tamanho", self.custom_row),
                                self.autostart_chk, self.vcam_chk, self.mirror_chk, opened=True)
        section("Recorte", ("Modelo de IA", self.model_box), ("Resolução interna da IA", self.quality_box),
                self.tta_chk, Level("Firmeza da borda", self.edge_sl, "Aumente se o fundo aparecer perto do corpo"),
                Level("Estabilização da borda", self.stab_sl, "Aumente se a borda tremer"))
        section("Acabamento do fundo", self.bokeh_chk,
                Level("Luz do fundo na borda", self.wrap_sl, "Aumente se a pessoa parecer colada no fundo"),
                Level("Remover reflexo de cor", self.fgr_sl, "Ajuda quando o fundo real tem cor forte"))
        section("Diagnóstico", self.preview_chk, self.mask_chk, self.reset_btn, self.stats_lbl)

        heading = QLabel("Fundo da câmera"); heading.setObjectName("heading")
        scrolled = QWidget(); scrolled.setObjectName("scrolled")
        options = QVBoxLayout(scrolled); options.setContentsMargins(16, 14, 16, 8); options.setSpacing(8)
        cam_label = QLabel("Câmera"); cam_label.setObjectName("heading")
        for w in (cam_label, self.cam_box, heading, self.mode_box, self.blur_row, self.img_btn, self.color_btn,
                  self.advanced):
            options.addWidget(w)
            if w is self.cam_box:
                options.addSpacing(6)
        options.addStretch()
        scroll = QScrollArea(); scroll.setWidget(scrolled); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); scroll.viewport().setAutoFillBackground(False)
        scrolled.setAutoFillBackground(False)
        self._ignore_wheel = IgnoreWheel(self)
        for kind in (QComboBox, QSpinBox, QSlider):
            for w in scrolled.findChildren(kind):
                w.installEventFilter(self._ignore_wheel)
        panel = QFrame(); panel.setObjectName("panel"); panel.setFixedWidth(348)
        side = QVBoxLayout(panel); side.setContentsMargins(0, 0, 0, 0); side.setSpacing(0)
        side.addWidget(scroll, 1)
        action = QVBoxLayout(); action.setContentsMargins(16, 8, 16, 16); action.addWidget(self.start_btn)
        side.addLayout(action)

        head = QHBoxLayout(); head.addWidget(title); head.addStretch(); head.addWidget(self.ui_box)
        foot = QHBoxLayout(); foot.setSpacing(10)
        foot.addWidget(self.status_dot); foot.addWidget(self.status_lbl, 1); foot.addWidget(self.tune_btn)
        left = QVBoxLayout(); left.setSpacing(12); left.addWidget(self.preview, 1); left.addLayout(foot)
        body = QHBoxLayout(); body.setSpacing(16); body.addLayout(left, 1); body.addWidget(panel)
        c = QWidget(); root = QVBoxLayout(c); root.setContentsMargins(16, 12, 16, 16); root.setSpacing(12)
        root.addLayout(head); root.addLayout(body, 1)
        self.setCentralWidget(c)
        c.setFocusPolicy(Qt.ClickFocus); c.setFocus()    # no button looks picked until Tab is used

        self.mode_box.changed.connect(self._show_mode_controls)
        self.mode_box.changed.connect(self.push_params)
        self.quality_box.currentIndexChanged.connect(self.push_params)
        for w in (self.blur_sl, self.edge_sl, self.fgr_sl, self.stab_sl, self.wrap_sl):
            w.valueChanged.connect(self.push_params)
        for w in (self.bokeh_chk, self.mirror_chk, self.tta_chk, self.mask_chk):
            w.toggled.connect(self.push_params)
        self._show_mode_controls()
        self._show_ui()

        self.preset_box.currentTextChanged.connect(self._show_custom_row)
        self._show_custom_row()
        self.measured_controls = (self.preset_box, self.custom_w, self.custom_h, self.custom_fps,
                                  self.model_box, self.quality_box, self.tta_chk)
        for w in (self.preset_box, self.model_box, self.quality_box):
            w.currentIndexChanged.connect(self._chosen_by_user)
        for w in (self.custom_w, self.custom_h, self.custom_fps):
            w.valueChanged.connect(self._chosen_by_user)
        self.tta_chk.toggled.connect(self._chosen_by_user)

        self.load_settings()
        self._show_choices()
        # these are only read when the pipeline starts, so a change while running restarts it
        for w in (self.cam_box, self.preset_box, self.model_box):
            w.currentIndexChanged.connect(self._restart_if_running)
        for w in (self.custom_w, self.custom_h, self.custom_fps):
            w.setKeyboardTracking(False)             # only when the number is complete, not at each digit
            w.valueChanged.connect(self._restart_if_running)
        self.vcam_chk.toggled.connect(self._restart_if_running)
        self.timer = QTimer(self); self.timer.timeout.connect(self.refresh); self.timer.start(33)

    # ---------- settings ----------
    def load_settings(self):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                s = json.load(f)
        except Exception:
            return
        try:
            for box, v in zip((self.custom_w, self.custom_h, self.custom_fps), s["custom"], strict=True):
                box.setValue(v)
        except (KeyError, TypeError, ValueError):
            pass                                     # file from an older version, or edited by hand
        for box, key in ((self.cam_box, "camera"), (self.preset_box, "preset"), (self.model_box, "model"),
                         (self.quality_box, "quality")):
            if key in s and box.findText(s[key]) >= 0:
                box.setCurrentText(s[key])
        self.mode_box.setCurrentText(s.get("mode", ""))
        self.ui_box.setCurrentText(s.get("ui", ADVANCED))    # files from older versions: keep every control in view
        self.blur_sl.setValue(s.get("blur", 60)); self.edge_sl.setValue(s.get("edge", 15))
        self.fgr_sl.setValue(s.get("fgr", 0)); self.mirror_chk.setChecked(s.get("mirror", False))
        self.tta_chk.setChecked(s.get("tta", True))
        self.stab_sl.setValue(s.get("stab", 50))
        self.wrap_sl.setValue(s.get("wrap", 30)); self.bokeh_chk.setChecked(s.get("bokeh", True))
        self.preview_chk.setChecked(s.get("preview", True))
        self.vcam_chk.setChecked(s.get("vcam", True))
        self.autostart_chk.setChecked(s.get("autostart", True))
        self.bg_path = s.get("bg_path"); self.bg_color = tuple(s.get("bg_color", self.bg_color))
        self.tuned_for = s.get("tuned_for")          # last: setting the controls above marks them as user-chosen

    def save_settings(self):
        s = dict(camera=self.cam_box.currentText(), preset=self.preset_box.currentText(),
                 model=self.model_box.currentText(),
                 mode=self.mode_box.currentText(), quality=self.quality_box.currentText(),
                 blur=self.blur_sl.value(), edge=self.edge_sl.value(), fgr=self.fgr_sl.value(), stab=self.stab_sl.value(),
                 wrap=self.wrap_sl.value(), bokeh=self.bokeh_chk.isChecked(),
                 preview=self.preview_chk.isChecked(),
                 mirror=self.mirror_chk.isChecked(), tta=self.tta_chk.isChecked(), vcam=self.vcam_chk.isChecked(),
                 bg_path=self.bg_path, bg_color=list(self.bg_color),
                 custom=[self.custom_w.value(), self.custom_h.value(), self.custom_fps.value()],
                 autostart=self.autostart_chk.isChecked(), tuned_for=self.tuned_for, ui=self.ui_box.currentText())
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)

    # ---------- simple / advanced ----------
    def _show_ui(self, *_):
        advanced = self.ui_box.currentText() == ADVANCED
        self.advanced.setVisible(advanced)
        if not advanced:                             # their switches are in the panel being hidden
            self.mask_chk.setChecked(False)
            self.preview_chk.setChecked(True)

    def _show_mode_controls(self, *_):
        mode = MODES[self.mode_box.currentText()]
        self.blur_row.setVisible(mode == "blur")
        self.img_btn.setVisible(mode == "image")
        self.color_btn.setVisible(mode == "color")

    def _show_choices(self):
        """The image and colour tiles show what the user picked."""
        pm = QPixmap(self.bg_path) if self.bg_path else QPixmap()
        self.image_tile.image = None if pm.isNull() else pm.scaledToWidth(320, Qt.SmoothTransformation)
        b, g, r = self.bg_color
        self.color_tile.color = QColor(r, g, b)
        self.image_tile.update(); self.color_tile.update()

    # ---------- format and automatic configuration ----------
    def selected_format(self) -> tuple[int, int, int]:
        if self.preset_box.currentText() == CUSTOM:
            return self.custom_w.value() & ~1, self.custom_h.value() & ~1, self.custom_fps.value()   # NV12: even sides
        return PRESETS[self.preset_box.currentText()]

    def _show_custom_row(self, *_):
        self.src_form.setRowVisible(self.custom_row, self.preset_box.currentText() == CUSTOM)

    def _chosen_by_user(self, *_):
        self.tuned_for = None
        if not self.pipeline:
            self.status_lbl.clear()

    def begin(self):
        """Called once, when the app opens."""
        self.start_after_tuning = self.autostart_chk.isChecked()
        self.tune_if_needed()
        if self.start_after_tuning and not self.tuner:
            self.start_after_tuning = False
            self.start()

    def tune_if_needed(self):
        if self.tuned_for is not None and self.tuned_for != hardware_id():
            self.start_tuning()

    def start_tuning(self):
        if self.tuner or self.pipeline:              # a running pipeline would share the GPU and spoil the timing
            return
        self.tuned_for = ""
        self._set_tuning(True)
        self.status_lbl.clear()
        self.tuner = AutoTuner()
        self._show_tuning()
        self.tuner.start()

    def _set_tuning(self, on: bool):
        for w in (*self.measured_controls, self.start_btn, self.tune_btn):
            w.setEnabled(not on)

    def _show_tuning(self):
        testing = f"Testando {self.tuner.step}. " if self.tuner.step else ""
        self.preview.say("Ajustando para o seu PC",
                         testing + "O resultado fica salvo.", self.tuner.progress)

    def _refresh_tuning(self):
        t = self.tuner
        if not t.done:
            self._show_tuning()
            return
        start, self.start_after_tuning = self.start_after_tuning, False
        self.tuner = None
        self._set_tuning(False)
        self.preview.say(*READY)
        if t.result is None:
            self.status_lbl.setText(f"Não foi possível medir: {t.error}\nEscolha o formato manualmente.")
            return
        self.apply_candidate(t.result.candidate)
        self.tuned_for = hardware_id()
        fps = 1000 / t.result.ms
        gpu = gpu_name() or "Este PC"
        summary = (
            f"{gpu}: configurado para {self.preset_box.currentText()}. A IA chega a {fps:.0f} fps assim."
            if t.result.fits else
            f"{gpu}: mesmo na opção mais leve a IA chega a {fps:.0f} fps. O vídeo pode travar.")
        self.status_lbl.setText(summary)
        self.tune_btn.setToolTip(summary)            # still there after the camera starts and the line above changes
        self.save_settings()
        if start:
            self.start()

    def apply_candidate(self, c: Candidate):
        self.preset_box.setCurrentText(key_of(PRESETS, (c.width, c.height, c.fps)))
        self.model_box.setCurrentText(key_of(MODELS, c.model))
        self.quality_box.setCurrentText(key_of(QUALITY, c.side))
        self.tta_chk.setChecked(c.tta)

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
            self._show_choices()
            self.mode_box.setCurrentText("Imagem de fundo")
            if self.pipeline:
                self.pipeline.set_background(path)

    def pick_color(self):
        b, g, r = self.bg_color
        c = QColorDialog.getColor(QColor(r, g, b), self, "Cor de fundo")
        if c.isValid():
            self.bg_color = (c.blue(), c.green(), c.red())
            self._show_choices()
            self.mode_box.setCurrentText("Cor sólida (chroma)")
            if self.pipeline:
                self.pipeline.set_color(self.bg_color)

    def toggle(self):
        if self.pipeline:
            self.stop()
        else:
            self.start()

    def start(self):
        w, h, fps = self.selected_format()
        cfg = PipelineConfig(camera_index=self.cam_box.currentIndex(), width=w, height=h, fps=fps,
                             model=MODELS[self.model_box.currentText()],
                             virtual_cam=self.vcam_chk.isChecked())
        self.pipeline = Pipeline(cfg, self.current_params())
        self.pipeline.set_background(self.bg_path)
        self.pipeline.set_color(self.bg_color)
        self.pipeline.start()
        self.preview.say("Ligando a câmera")
        self._show_running(True)
        self.save_settings()

    def stop(self):
        if self.pipeline:
            self.pipeline.stop()
            self.pipeline.join(timeout=3)
            self.pipeline = None
            self._last_shown = None
            self.preview.say(*READY)
            self.status_lbl.clear()
            self.status_dot.set("idle")
        self._show_running(False)

    def _show_running(self, on: bool):
        self.start_btn.setText("Parar" if on else "Iniciar")
        self.start_btn.setProperty("running", on)
        self.start_btn.style().unpolish(self.start_btn); self.start_btn.style().polish(self.start_btn)
        self.tune_btn.setEnabled(not on)

    def _restart_if_running(self, *_):
        if self.pipeline:
            self.stop()
            self.start()

    def _status_text(self, s) -> str:
        if s.status != "rodando":
            return s.status.capitalize()
        text = f"Rodando a {s.out_fps:.0f} fps. "
        if not self.vcam_chk.isChecked():
            return text + "A câmera virtual está desligada."
        if s.vcam.startswith("indisponível"):
            return text + "Para usar em chamadas, instale o OBS Studio e reinicie o BlurCam."
        return text + "Na chamada, escolha a câmera \"OBS Virtual Camera\"."

    def refresh(self):
        if self.tuner:
            self._refresh_tuning()
        p = self.pipeline
        if not p:
            return
        s = p.stats
        if s.status == "erro":
            self.stop()
            self.stats_lbl.setText(f"Erro: {s.error}")
            self.preview.say("Não foi possível iniciar", s.error)
            self.status_lbl.setText("Corrija o problema e clique em Iniciar.")
            self.status_dot.set("warn")
            return
        self.status_lbl.setText(self._status_text(s))
        self.status_dot.set("idle" if s.status != "rodando" else "warn" if s.vcam.startswith("indisponível") else "ok")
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
        self.preview.say("Prévia desligada", "A câmera virtual continua recebendo a imagem normalmente.")

    def _preview_toggled(self, on: bool):
        if not on:
            self._show_preview_placeholder()
        elif not self.pipeline:
            self.preview.say(*READY)

    def changeEvent(self, e):
        # minimised: pause the preview and slow the UI timer down; processing is not affected
        if e.type() == QEvent.WindowStateChange:
            self.timer.setInterval(500 if self.isMinimized() else 33)
        super().changeEvent(e)

    def closeEvent(self, e):
        if self.tuner:
            self.tuner.cancel()
            self.tuner.join(timeout=5)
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
    apply_theme(app)
    w = MainWindow()
    w.resize(1280, 760)
    w.show()
    w.begin()
    sys.exit(app.exec())
