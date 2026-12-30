"""Look of the window: neutral graphite, with red kept for what is selected and for the main action.
Warnings are amber, so red never has to mean "error"."""
from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle,
    QVBoxLayout, QWidget,
)

WINDOW, PANEL, CONTROL, LINE = "#1c1c1e", "#29292c", "#3a3a3e", "#5c5c62"
TEXT, MUTED, OFF = "#f2f2f2", "#b8b8bd", "#85858b"
RED, RED_HOVER, OK, WARN = "#d81f2a", "#ea3540", "#5fbf7f", "#f0a63c"

_CHEVRON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "assets", "chevron.svg").replace("\\", "/")

QSS = f"""
QToolTip {{ color: {TEXT}; background: {CONTROL}; border: 1px solid {LINE}; padding: 4px; }}
#title {{ font-family: Bahnschrift; font-size: 22px; font-weight: 600; }}
#preview {{ background: #121213; border-radius: 8px; }}
#panel {{ background: {PANEL}; border-radius: 8px; }}
#panel QScrollArea, #scrolled {{ background: transparent; border: none; }}
#option {{ background: {CONTROL}; border: 2px solid {CONTROL}; border-radius: 6px; }}
#option:hover {{ border-color: {LINE}; }}
#option[picked="true"] {{ background: #313135; border-color: {RED}; }}
#heading {{ font-family: Bahnschrift; font-size: 15px; font-weight: 600; }}
#muted {{ color: {MUTED}; }}

QPushButton {{ padding: 7px 14px; color: {TEXT}; background: {CONTROL}; border: 2px solid {CONTROL}; border-radius: 5px; }}
QPushButton:hover {{ background: #48484d; }}
QPushButton:focus {{ border-color: {TEXT}; }}
QPushButton:disabled {{ color: {OFF}; background: {PANEL}; border-color: {PANEL}; }}
QPushButton#start {{ font-family: Bahnschrift; font-size: 18px; font-weight: 600; min-height: 34px;
                     background: {RED}; border-color: {RED}; }}
QPushButton#start:hover {{ background: {RED_HOVER}; }}
QPushButton#start:focus {{ border-color: {TEXT}; }}
QPushButton#start[running="true"] {{ background: transparent; border-color: {LINE}; }}
QPushButton#start[running="true"]:hover {{ background: {CONTROL}; }}
QPushButton#start[running="true"]:focus {{ border-color: {TEXT}; }}
QPushButton#start:disabled {{ color: {OFF}; background: {CONTROL}; border-color: {CONTROL}; }}
QPushButton#segment {{ color: {MUTED}; background: {PANEL}; border-color: {PANEL}; }}
QPushButton#segment:hover {{ color: {TEXT}; }}
QPushButton#segment:checked {{ color: {TEXT}; background: {CONTROL}; border-color: {CONTROL}; }}
QPushButton#segment:focus {{ border-color: {TEXT}; }}

QComboBox, QSpinBox {{ min-height: 20px; padding: 6px 10px; color: {TEXT}; background: {CONTROL};
                       border: 2px solid {CONTROL}; border-radius: 5px; }}
QComboBox:hover, QSpinBox:hover {{ border-color: {LINE}; }}
QComboBox:focus, QSpinBox:focus {{ border-color: {TEXT}; }}
QComboBox:disabled, QSpinBox:disabled {{ color: {OFF}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url("{_CHEVRON}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ color: {TEXT}; background: {CONTROL}; border: 1px solid {LINE};
                               selection-background-color: {RED}; selection-color: {TEXT}; outline: none; }}

QSlider {{ min-height: 22px; }}
QSlider#bokeh {{ min-height: 48px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {RED}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 12px; margin: -6px 0; background: {TEXT}; border: 2px solid {TEXT}; border-radius: 8px; }}
QSlider::handle:horizontal:focus {{ background: {RED}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }}
QScrollBar::handle:vertical {{ min-height: 32px; background: {LINE}; border-radius: 5px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: none; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    p, R = QPalette(), QPalette.ColorRole
    for role, color in ((R.Window, WINDOW), (R.WindowText, TEXT), (R.Base, CONTROL), (R.Text, TEXT),
                        (R.Button, CONTROL), (R.ButtonText, TEXT), (R.Highlight, RED), (R.HighlightedText, TEXT)):
        p.setColor(role, QColor(color))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(OFF))
    app.setPalette(p)
    app.setStyleSheet(QSS)


class IgnoreWheel(QObject):
    """Scrolling the panel must not change the sliders and lists that pass under the mouse."""
    def eventFilter(self, _, e):
        if e.type() == QEvent.Type.Wheel:
            e.ignore()
            return True
        return False


class Choice(QWidget):
    """Mutually exclusive buttons."""
    changed = Signal(str)

    def __init__(self, buttons, columns: int, spacing: int = 0):
        super().__init__()
        self._group = QButtonGroup(self)
        grid = QGridLayout(self); grid.setContentsMargins(0, 0, 0, 0); grid.setSpacing(spacing)
        self.buttons = {b.text(): b for b in buttons}
        for i, b in enumerate(self.buttons.values()):
            b.setCheckable(True)
            self._group.addButton(b); grid.addWidget(b, i // columns, i % columns)
        next(iter(self.buttons.values())).setChecked(True)
        self._group.buttonToggled.connect(lambda b, on: on and self.changed.emit(b.text()))

    def currentText(self) -> str:
        return self._group.checkedButton().text()

    def setCurrentText(self, text: str) -> None:
        if text in self.buttons:
            self.buttons[text].setChecked(True)


def segment(text: str) -> QPushButton:
    b = QPushButton(text); b.setObjectName("segment")
    return b


class Options(QWidget):
    """Mutually exclusive buttons, one below the other. The picked one shows its settings right under it."""
    changed = Signal(str)

    def __init__(self, items):
        super().__init__()
        self._group = QButtonGroup(self)
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(6)
        self.buttons, self.settings = {}, {}
        for button, settings in items:
            frame = QFrame(); frame.setObjectName("option")
            inner = QVBoxLayout(frame); inner.setContentsMargins(0, 0, 0, 0); inner.setSpacing(0)
            inner.addWidget(button)
            if settings:
                settings.layout().setContentsMargins(10, 4, 10, 10)
                settings.hide(); inner.addWidget(settings)
            button.setCheckable(True); self._group.addButton(button); box.addWidget(frame)
            self.buttons[button.text()], self.settings[button.text()] = button, settings
        self._group.buttonToggled.connect(self._toggled)
        next(iter(self.buttons.values())).setChecked(True)

    def _toggled(self, button, on: bool):
        frame = button.parentWidget()
        frame.setProperty("picked", on); frame.style().unpolish(frame); frame.style().polish(frame)
        if self.settings[button.text()]:
            self.settings[button.text()].setVisible(on)
        if on:
            self.changed.emit(button.text())

    def currentText(self) -> str:
        return self._group.checkedButton().text()

    def setCurrentText(self, text: str) -> None:
        if text in self.buttons:
            self.buttons[text].setChecked(True)


class SwitchOption(QFrame):
    """Switch that shows its settings under it while it is on."""
    def __init__(self, switch: Switch, settings: QWidget):
        super().__init__()
        self.setObjectName("option")
        box = QVBoxLayout(self); box.setContentsMargins(10, 6, 10, 6); box.setSpacing(4)
        box.addWidget(switch); box.addWidget(settings)
        settings.setVisible(switch.isChecked()); switch.toggled.connect(settings.setVisible)


class Picks(QWidget):
    """Row of small pictures or colours to choose from."""
    picked = Signal(object)

    def __init__(self, height: int):
        super().__init__()
        self._height, self._values = height, []
        self._row = QHBoxLayout(self); self._row.setContentsMargins(0, 0, 0, 0); self._row.setSpacing(6)

    def show_items(self, items, current) -> None:
        """items: (value, name, QPixmap or QColor)."""
        if [i[0] for i in items] != self._values:                     # else keep the buttons, and keyboard focus with them
            self._values = [i[0] for i in items]
            while self._row.count():
                old = self._row.takeAt(0).widget(); old.hide(); old.deleteLater()
            for value, name, look in items:
                b = _Pick(look, self._height); b.setToolTip(name); b.setAccessibleName(name)
                b.clicked.connect(lambda _=False, v=value: self.picked.emit(v))
                self._row.addWidget(b)
        for i, value in enumerate(self._values):
            self._row.itemAt(i).widget().setChecked(value == current)
        self.setVisible(bool(items))


def _draw_cover(g, r: QRectF, pm: QPixmap) -> None:
    k = max(r.width() / pm.width(), r.height() / pm.height())
    w, h = r.width() / k, r.height() / k
    g.drawPixmap(r, pm, QRectF((pm.width() - w) / 2, (pm.height() - h) / 2, w, h))


class _Pick(QPushButton):
    def __init__(self, look, height: int):
        super().__init__()
        self.look = look
        self.setCheckable(True); self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(height); self.setMinimumWidth(24)

    def nextCheckState(self):
        pass                                                          # the window decides, after applying the choice

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        clip = QPainterPath(); clip.addRoundedRect(r, 4, 4)
        g.save(); g.setClipPath(clip)
        if isinstance(self.look, QPixmap):
            _draw_cover(g, r, self.look)
        else:
            g.fillRect(r, self.look)
        g.restore()
        picked = self.isChecked()
        g.setPen(QPen(QColor(TEXT if self.hasFocus() else RED if picked else TEXT if self.underMouse() else LINE),
                      3 if picked else 1.5))
        g.drawRoundedRect(r, 4, 4)


class EffectButton(QPushButton):
    """Name of the effect and what it does to a small scene. Image and colour show the user's own choice."""
    LIGHTS = ((.12, .24, "#e8b36a"), (.27, .52, "#8fa6bd"), (.78, .2, "#e8b36a"), (.9, .5, "#c96a5c"), (.66, .42, "#8fa6bd"))

    def __init__(self, name: str, label: str, mode: str):
        super().__init__(name)
        self.label, self.mode = label, mode
        self.color = QColor("#40b100")
        self.image: QPixmap | None = None
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def sizeHint(self) -> QSize:
        return QSize(200, 48)

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(8, 7, 56, 34)
        clip = QPainterPath(); clip.addRoundedRect(r, 4, 4)
        g.save(); g.setClipPath(clip)
        self._background(g, r)
        self._person(g, r)
        g.restore()
        picked = self.isChecked()
        if self.hasFocus():
            g.setPen(QPen(QColor(TEXT), 2)); g.setBrush(Qt.BrushStyle.NoBrush)
            g.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 4, 4)
        f = self.font(); f.setBold(picked); g.setFont(f)
        g.setPen(QColor(TEXT))
        g.drawText(self.rect().adjusted(76, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, self.label)

    def _background(self, g, r):
        at = lambda x, y: QPointF(r.x() + r.width() * x, r.y() + r.height() * y)
        g.setPen(Qt.PenStyle.NoPen)
        if self.mode == "color":
            g.fillRect(r, self.color)
        elif self.mode == "image" and self.image:
            _draw_cover(g, r, self.image)
        elif self.mode == "image":
            sky = QLinearGradient(r.topLeft(), r.bottomLeft())
            sky.setColorAt(0, QColor("#6f8ea8")); sky.setColorAt(1, QColor("#d9c3a5"))
            g.fillRect(r, sky)
            for pts, c in ((((0, .62), (.25, .3), (.55, .75), (.8, .38), (1, .6), (1, 1), (0, 1)), "#54646f"),
                           (((0, .85), (.4, .7), (1, .88), (1, 1), (0, 1)), "#37444c")):
                g.setBrush(QColor(c)); g.drawPolygon(QPolygonF([at(*p) for p in pts]))
        else:
            blur = self.mode == "blur"
            g.fillRect(r, QColor("#4a4a50"))
            if not blur:                                              # shelves: detail the blur makes disappear
                g.setPen(QPen(QColor("#77777e"), 1))
                for y in (.34, .62):
                    g.drawLine(at(0, y), at(1, y))
                g.setPen(Qt.PenStyle.NoPen)
            for x, y, c in self.LIGHTS:
                q = QColor(c); q.setAlpha(120 if blur else 255); g.setBrush(q)
                size = r.height() * (.2 if blur else .06)
                g.drawEllipse(at(x, y), size, size)

    def _person(self, g, r):
        cx, h = r.center().x(), r.height()
        g.setPen(Qt.PenStyle.NoPen); g.setBrush(QColor("#ececee"))
        g.drawEllipse(QPointF(cx, r.y() + h * .42), h * .17, h * .2)
        g.drawRoundedRect(QRectF(cx - h * .38, r.y() + h * .68, h * .76, h * .6), h * .24, h * .24)


class Switch(QCheckBox):
    """Label on the left, on/off switch on the right."""
    def __init__(self, text: str, checked: bool = False, tip: str = ""):
        super().__init__(text)
        self.setChecked(checked); self.setToolTip(tip)
        self.setMinimumHeight(28)

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, enabled = self.isChecked(), self.isEnabled()
        g.setPen(QColor(TEXT if enabled else OFF))
        g.drawText(self.rect().adjusted(0, 0, -46, 0), Qt.AlignmentFlag.AlignVCenter, self.text())
        r = QRectF(self.width() - 39, self.height() / 2 - 10, 37, 20)
        g.setPen(QPen(QColor(TEXT), 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        g.setBrush(QColor(LINE if not on or not enabled else RED)); g.drawRoundedRect(r, 10, 10)
        g.setPen(Qt.PenStyle.NoPen); g.setBrush(QColor(TEXT if enabled else OFF))
        g.drawEllipse(QPointF(r.right() - 10 if on else r.left() + 10, r.center().y()), 7, 7)


class Level(QWidget):
    """Slider with its name and value."""
    def __init__(self, name: str, slider: QSlider, tip: str = ""):
        super().__init__()
        slider.setAccessibleName(name); self.setToolTip(tip)
        value = QLabel(f"{slider.value()}%"); value.setObjectName("muted")
        slider.valueChanged.connect(lambda v: value.setText(f"{v}%"))
        top = QHBoxLayout(); top.addWidget(QLabel(name)); top.addStretch(); top.addWidget(value)
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(2)
        box.addLayout(top); box.addWidget(slider)


class Section(QWidget):
    """Group of settings that opens and closes."""
    def __init__(self, name: str, body: QWidget, opened: bool = False):
        super().__init__()
        self.head = _SectionHead(name); self.head.setCheckable(True); self.head.setChecked(opened)
        body.setVisible(opened); self.head.toggled.connect(body.setVisible)
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(6)
        box.addWidget(self.head); box.addWidget(body)


class _SectionHead(QPushButton):
    def sizeHint(self) -> QSize:
        return QSize(200, 38)

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setPen(QPen(QColor(CONTROL), 1)); g.drawLine(0, 0, self.width(), 0)
        f = QFont("Bahnschrift"); f.setPixelSize(15); f.setWeight(QFont.Weight.DemiBold); g.setFont(f)
        g.setPen(QColor(TEXT)); g.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter, self.text())
        x, y, d = self.width() - 12, self.height() / 2, -3 if self.isChecked() else 3
        g.setPen(QPen(QColor(TEXT if self.underMouse() else MUTED), 1.8))
        g.drawPolyline(QPolygonF([QPointF(x - 5, y - d), QPointF(x, y + d), QPointF(x + 5, y - d)]))
        if self.hasFocus():
            g.setPen(QPen(QColor(TEXT), 2)); g.drawRoundedRect(QRectF(self.rect()).adjusted(1, 3, -1, -1), 4, 4)


class BokehSlider(QSlider):
    """Blur strength: points of light that grow into discs, as they do when a lens opens."""
    DISCS = 9

    def __init__(self, value: int):
        super().__init__(Qt.Orientation.Horizontal)
        self.setRange(0, 100); self.setValue(value)
        self.setPageStep(10)
        self.setObjectName("bokeh")

    def _x(self, value: float) -> float:
        return 12 + (self.width() - 24) * value / 100

    def _drag(self, e):
        self.setValue(QStyle.sliderValueFromPosition(0, 100, round(e.position().x()) - 12, self.width() - 24))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._drag(e)

    def mouseReleaseEvent(self, e):
        pass

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i in range(self.DISCS):
            at = 100 * i / (self.DISCS - 1)
            r, lit = 2 + 9 * i / (self.DISCS - 1), at <= self.value()
            fill = QColor(TEXT); fill.setAlpha(90)
            g.setPen(QPen(QColor(TEXT if lit else LINE), 1.4)); g.setBrush(fill if lit else Qt.BrushStyle.NoBrush)
            g.drawEllipse(QPointF(self._x(at), 14), r, r)
        x, y = self._x(self.value()), 38
        g.setPen(QPen(QColor(LINE), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        g.drawLine(QPointF(self._x(0), y), QPointF(self._x(100), y))
        g.setPen(QPen(QColor(RED), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        g.drawLine(QPointF(self._x(0), y), QPointF(x, y))
        g.setPen(QPen(QColor(TEXT), 2)); g.setBrush(QColor(RED if self.hasFocus() else TEXT))
        g.drawEllipse(QPointF(x, y), 7, 7)


class Stage(QLabel):
    """Large area: the video or, when there is none, what is happening and what to do."""
    def __init__(self):
        super().__init__()
        self.setObjectName("preview"); self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title, self.detail, self.progress = "", "", None

    def say(self, title: str, detail: str = "", progress: float | None = None) -> None:
        if self.pixmap().isNull() and (title, detail, progress) == (self.title, self.detail, self.progress):
            return
        self.clear()
        self.title, self.detail, self.progress = title, detail, progress
        self.setAccessibleName(f"{title}. {detail}"); self.update()

    def paintEvent(self, e):
        super().paintEvent(e)                                         # background and video
        if not self.pixmap().isNull():
            return
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = min(self.width() - 48, 460)
        x, y = (self.width() - w) / 2, self.height() / 2 - 44
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap
        f = QFont("Bahnschrift"); f.setPixelSize(24); f.setWeight(QFont.Weight.DemiBold); g.setFont(f)
        g.setPen(QColor(TEXT)); used = g.drawText(QRectF(x, y, w, 90), flags, self.title)
        y += used.height() + 10
        f = QFont("Segoe UI"); f.setPixelSize(15); g.setFont(f)
        g.setPen(QColor(MUTED)); used = g.drawText(QRectF(x, y, w, 120), flags, self.detail)
        if self.progress is not None:
            y += used.height() + 22
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(QColor(CONTROL)); g.drawRoundedRect(QRectF(x + w * .15, y, w * .7, 6), 3, 3)
            g.setBrush(QColor(RED)); g.drawRoundedRect(QRectF(x + w * .15, y, w * .7 * self.progress, 6), 3, 3)


class StatusDot(QWidget):
    COLORS = {"ok": OK, "warn": WARN}

    def __init__(self):
        super().__init__()
        self.state = "idle"; self.setFixedSize(12, 12)

    def set(self, state: str) -> None:
        if state != self.state:
            self.state = state; self.update()

    def paintEvent(self, _):
        if self.state not in self.COLORS:
            return
        g = QPainter(self); g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setPen(Qt.PenStyle.NoPen); g.setBrush(QColor(self.COLORS[self.state])); g.drawEllipse(1, 1, 10, 10)
