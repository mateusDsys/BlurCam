"""Look of the window: photographer's grey-card neutrals (they do not bias how the video's colours are judged)
and the yellow used for lens engravings."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QButtonGroup, QHBoxLayout, QPushButton, QSlider, QStyle, QWidget

SHADOW, BODY, PANEL, LINE = "#242628", "#3b3d3f", "#484a4d", "#686b6e"
TEXT, MUTED, MARK = "#f3f3f0", "#c6c8ca", "#f5c518"

QSS = f"""
QToolTip {{ color: {TEXT}; background: {SHADOW}; border: 1px solid {LINE}; }}
#title {{ font-family: Bahnschrift; font-size: 20px; font-weight: 600; }}
#preview {{ background: {SHADOW}; color: {MUTED}; font-size: 16px; }}
#status {{ color: {MUTED}; }}
#start {{ font-family: Bahnschrift; font-size: 18px; font-weight: 600; min-width: 132px; min-height: 48px;
          color: {SHADOW}; background: {MARK}; border: 2px solid {MARK}; border-radius: 4px; }}
#start:hover {{ background: #ffd84a; }}
#start:focus {{ border-color: {TEXT}; }}
#start[running="true"] {{ color: {TEXT}; background: transparent; border-color: {TEXT}; }}
#start[running="true"]:hover {{ background: {PANEL}; }}
#start[running="true"]:focus {{ border-color: {MARK}; }}
#start:disabled {{ color: {MUTED}; background: {PANEL}; border-color: {PANEL}; }}
#segment {{ padding: 7px 14px; color: {TEXT}; background: {SHADOW}; border: 2px solid {SHADOW}; }}
#segment:hover {{ background: {PANEL}; }}
#segment:checked {{ color: {SHADOW}; background: {TEXT}; border-color: {TEXT}; }}
#segment:focus {{ border-color: {MARK}; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    p, R = QPalette(), QPalette.ColorRole
    for role, color in ((R.Window, BODY), (R.WindowText, TEXT), (R.Base, SHADOW), (R.AlternateBase, PANEL),
                        (R.Text, TEXT), (R.Button, PANEL), (R.ButtonText, TEXT), (R.PlaceholderText, MUTED),
                        (R.Highlight, MARK), (R.HighlightedText, SHADOW)):
        p.setColor(role, QColor(color))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor("#94979a"))
    app.setPalette(p)
    app.setStyleSheet(QSS)


class Segments(QWidget):
    """Row of mutually exclusive buttons."""
    changed = Signal(str)

    def __init__(self, options):
        super().__init__()
        self._group = QButtonGroup(self)
        row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(0)
        self._buttons = {}
        for text in options:
            b = QPushButton(text); b.setObjectName("segment"); b.setCheckable(True)
            self._group.addButton(b); row.addWidget(b)
            self._buttons[text] = b
        next(iter(self._buttons.values())).setChecked(True)
        self._group.buttonToggled.connect(lambda b, on: on and self.changed.emit(b.text()))

    def currentText(self) -> str:
        return self._group.checkedButton().text()

    def setCurrentText(self, text: str) -> None:
        if text in self._buttons:
            self._buttons[text].setChecked(True)


class BokehSlider(QSlider):
    """Blur strength: points of light that grow into discs, as they do when a lens opens."""
    DISCS = 9

    def __init__(self, value: int):
        super().__init__(Qt.Orientation.Horizontal)
        self.setRange(0, 100); self.setValue(value)
        self.setPageStep(10)
        self.setMinimumSize(260, 44)
        self.setAccessibleName("Intensidade do desfoque")

    def _x(self, value: float) -> float:
        return 16 + (self.width() - 32) * value / 100

    def _drag(self, e):
        self.setValue(QStyle.sliderValueFromPosition(0, 100, round(e.position().x()) - 16, self.width() - 32))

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
        on = self.isEnabled()
        for i in range(self.DISCS):
            at = 100 * i / (self.DISCS - 1)
            r, lit = 2 + 10 * i / (self.DISCS - 1), on and at <= self.value()
            g.setPen(QPen(QColor(MARK if lit else LINE), 1.5))
            fill = QColor(MARK); fill.setAlpha(110)
            g.setBrush(fill if lit else Qt.BrushStyle.NoBrush)
            g.drawEllipse(QPointF(self._x(at), 16), r, r)
        g.setPen(QPen(QColor(LINE), 2)); g.drawLine(QPointF(16, 37), QPointF(self.width() - 16, 37))
        x = self._x(self.value())
        g.setPen(QPen(QColor(MARK if self.hasFocus() else TEXT), 2)); g.setBrush(QColor(TEXT if on else LINE))
        g.drawRoundedRect(QRectF(x - 4, 31, 8, 12), 2, 2)
