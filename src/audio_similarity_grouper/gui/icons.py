"""
Consistent, theme-aware vector icons drawn with QPainter (one stroke style for the whole application) and the
small indicator images (checkboxes, radio buttons, arrows) used by the style sheets.
"""

from __future__ import annotations

import atexit
import math
import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import QDir, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

AMBER = "#D99510"  # Slightly toned down from #E8A317 / #E5534B (too bright with white text).
GREEN = "#2EA043"
RED = "#D64C44"
ICON_SIZES = (16, 20, 24, 32, 48)
SEMANTIC_COLORS = {"pause": AMBER, "resume": GREEN, "cancel": RED}
ON_COLOR_ICON = "#FFFFFF"


def _pen(color: QColor, width: float = 1.8) -> QPen:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def _folder_path() -> QPainterPath:
    p = QPainterPath()
    p.moveTo(3, 7.5)
    p.lineTo(3, 18.5)
    p.quadTo(3, 20, 4.5, 20)
    p.lineTo(19.5, 20)
    p.quadTo(21, 20, 21, 18.5)
    p.lineTo(21, 9.5)
    p.quadTo(21, 8, 19.5, 8)
    p.lineTo(11.5, 8)
    p.lineTo(9.5, 5.5)
    p.lineTo(4.5, 5.5)
    p.quadTo(3, 5.5, 3, 7)
    return p


def _cylinder(p: QPainter, x: float, y: float, w: float, h: float) -> None:
    eh = h * 0.28
    p.drawEllipse(QRectF(x, y, w, eh))
    path = QPainterPath()
    path.moveTo(x, y + eh / 2)
    path.lineTo(x, y + h - eh / 2)
    path.arcTo(QRectF(x, y + h - eh, w, eh), 180, 180)
    path.lineTo(x + w, y + eh / 2)
    p.drawPath(path)
    mid = QPainterPath()
    mid.moveTo(x, y + h / 2)
    mid.arcTo(QRectF(x, y + h / 2 - eh / 2, w, eh), 180, 180)
    p.drawPath(mid)


def _arrow(p: QPainter, x1, y1, x2, y2, head: float = 3.5) -> None:
    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
    ang = math.atan2(y2 - y1, x2 - x1)
    for d in (2.5, -2.5):
        p.drawLine(QPointF(x2, y2), QPointF(x2 - head * math.cos(ang + d * 0.25), y2 - head * math.sin(ang + d * 0.25)))


def _badge_x(p: QPainter) -> None:
    p.setPen(_pen(QColor(RED), 2.2))
    p.drawLine(QPointF(15.5, 15.5), QPointF(21, 21))
    p.drawLine(QPointF(21, 15.5), QPointF(15.5, 21))


def draw(name: str, p: QPainter, c: QColor) -> None:
    """Draws icon 'name' on a 24x24 logical canvas."""
    p.setPen(_pen(c))
    p.setBrush(Qt.NoBrush)
    if name == "input_folder":
        p.drawPath(_folder_path())
        p.setBrush(c)
        p.drawEllipse(QRectF(9.2, 14.6, 3.6, 3.0))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(12.6, 16), QPointF(12.6, 10.5))
        p.drawLine(QPointF(12.6, 10.5), QPointF(15.5, 11.5))
    elif name == "output_folder":
        p.drawPath(_folder_path())
        _arrow(p, 9.5, 17, 15, 11.5, 3.2)
    elif name == "analyze":
        for x, h in ((4, 4), (7.5, 10), (11, 15), (14.5, 8), (18, 12), (21, 5)):
            p.drawLine(QPointF(x, 12 - h / 2), QPointF(x, 12 + h / 2))
    elif name == "autok":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        p.drawEllipse(QRectF(7, 7, 10, 10))
        p.setBrush(c)
        p.drawEllipse(QRectF(10.5, 10.5, 3, 3))
    elif name == "preview":
        path = QPainterPath()
        path.moveTo(2.5, 12)
        path.quadTo(12, 3, 21.5, 12)
        path.quadTo(12, 21, 2.5, 12)
        p.drawPath(path)
        p.drawEllipse(QRectF(9, 9, 6, 6))
    elif name == "group":
        for x, y in ((3.5, 3.5), (13, 3.5), (3.5, 13), (13, 13)):
            p.drawRoundedRect(QRectF(x, y, 7.5, 7.5), 1.8, 1.8)
    elif name == "all_in_one":
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(3, 5.5), QPointF(12, 12), QPointF(3, 18.5)]))
        p.drawPolygon(QPolygonF([QPointF(12, 5.5), QPointF(21, 12), QPointF(12, 18.5)]))
    elif name == "pause":
        p.setBrush(c)
        p.drawRoundedRect(QRectF(6, 4.5, 4, 15), 1.2, 1.2)
        p.drawRoundedRect(QRectF(14, 4.5, 4, 15), 1.2, 1.2)
    elif name == "resume":
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(7, 4.5), QPointF(19.5, 12), QPointF(7, 19.5)]))
    elif name == "cancel":
        p.setBrush(c)
        p.drawRoundedRect(QRectF(5, 5, 14, 14), 2.5, 2.5)
    elif name == "database":
        _cylinder(p, 5, 3, 14, 18)
    elif name == "delete_database":
        _cylinder(p, 3.5, 3, 12.5, 16)
        _badge_x(p)
    elif name == "backup":
        _cylinder(p, 3.5, 3, 12.5, 16)
        p.setPen(_pen(c, 2.0))
        _arrow(p, 18.5, 13, 18.5, 21.5, 3)
    elif name == "restore":
        rect = QRectF(4, 4, 16, 16)
        p.drawArc(rect, 100 * 16, 280 * 16)
        _arrow(p, 7.5, 3.5, 11.5, 4.2, 3.2)
        p.drawLine(QPointF(12, 8.5), QPointF(12, 12.5))
        p.drawLine(QPointF(12, 12.5), QPointF(15, 14.5))
    elif name == "compact":
        _arrow(p, 12, 2.5, 12, 9.5, 3.5)
        _arrow(p, 12, 21.5, 12, 14.5, 3.5)
        p.drawLine(QPointF(4, 12), QPointF(20, 12))
    elif name == "prune":
        _cylinder(p, 3.5, 3, 12.5, 16)
        p.setPen(_pen(QColor(AMBER), 2.2))
        p.drawLine(QPointF(15.5, 18.5), QPointF(21.5, 18.5))
    elif name == "integrity":
        path = QPainterPath()
        path.moveTo(12, 2.5)
        path.lineTo(20, 5.5)
        path.lineTo(20, 11)
        path.quadTo(20, 18, 12, 21.5)
        path.quadTo(4, 18, 4, 11)
        path.lineTo(4, 5.5)
        path.closeSubpath()
        p.drawPath(path)
        p.drawPolyline(QPolygonF([QPointF(8.5, 12), QPointF(11, 14.5), QPointF(15.5, 9.5)]))
    elif name == "stats":
        p.drawLine(QPointF(3.5, 20.5), QPointF(20.5, 20.5))
        p.setPen(_pen(c, 3.4))
        for x, top in ((7, 12), (12, 5.5), (17, 9)):
            p.drawLine(QPointF(x, 17.5), QPointF(x, top))
    elif name == "export":
        p.drawPolyline(QPolygonF([QPointF(4, 14), QPointF(4, 20), QPointF(20, 20), QPointF(20, 14)]))
        _arrow(p, 12, 16, 12, 3.5, 4)
    elif name == "table":
        p.drawRoundedRect(QRectF(3.5, 4.5, 17, 15), 1.8, 1.8)
        p.drawLine(QPointF(3.5, 9.5), QPointF(20.5, 9.5))
        p.drawLine(QPointF(3.5, 14.5), QPointF(20.5, 14.5))
        p.drawLine(QPointF(10, 4.5), QPointF(10, 19.5))
    elif name == "log":
        p.drawRoundedRect(QRectF(5, 2.5, 14, 19), 1.8, 1.8)
        for y in (8, 12, 16):
            p.drawLine(QPointF(8.5, y), QPointF(15.5, y))
    elif name == "clear":
        p.drawLine(QPointF(4, 6.5), QPointF(20, 6.5))
        p.drawPolyline(QPolygonF([QPointF(9, 6.5), QPointF(9.8, 3.5), QPointF(14.2, 3.5), QPointF(15, 6.5)]))
        p.drawPolyline(QPolygonF([QPointF(6, 6.5), QPointF(7.2, 20.5), QPointF(16.8, 20.5), QPointF(18, 6.5)]))
        p.drawLine(QPointF(10.5, 10), QPointF(10.5, 17))
        p.drawLine(QPointF(13.5, 10), QPointF(13.5, 17))
    elif name == "exit":
        p.drawArc(QRectF(4, 4.5, 16, 16), 125 * 16, 290 * 16)
        p.drawLine(QPointF(12, 2.5), QPointF(12, 11.5))
    elif name == "about":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        p.drawLine(QPointF(12, 10.5), QPointF(12, 16.5))
        p.setBrush(c)
        p.drawEllipse(QRectF(11, 6.4, 2, 2))
    elif name == "checklist":
        for y in (6, 12, 18):
            p.drawPolyline(QPolygonF([QPointF(3, y), QPointF(4.8, y + 1.8), QPointF(8, y - 1.6)]))
            p.drawLine(QPointF(11, y), QPointF(21, y))
    elif name == "recent":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        p.drawPolyline(QPolygonF([QPointF(12, 7), QPointF(12, 12), QPointF(15.5, 14)]))
    elif name == "theme":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        path = QPainterPath()
        path.moveTo(12, 3)
        path.arcTo(QRectF(3, 3, 18, 18), 90, -180)
        path.closeSubpath()
        p.setBrush(c)
        p.drawPath(path)
    elif name == "tray":
        p.drawRoundedRect(QRectF(3, 4, 18, 16), 1.8, 1.8)
        p.drawLine(QPointF(3, 16), QPointF(21, 16))
        p.setBrush(c)
        p.drawRoundedRect(QRectF(15.5, 17.2, 3.5, 1.8), 0.5, 0.5)
    elif name == "autoscroll":
        for y, w in ((5, 11), (9, 8), (13, 11)):
            p.drawLine(QPointF(3.5, y), QPointF(3.5 + w, y))
        p.drawLine(QPointF(3.5, 20.5), QPointF(20.5, 20.5))
        _arrow(p, 18.5, 3.5, 18.5, 17, 3.4)
    elif name == "minimize_tray":
        p.drawPolyline(QPolygonF([QPointF(3, 11), QPointF(3, 3.5), QPointF(21, 3.5), QPointF(21, 11)]))
        p.drawLine(QPointF(3, 7.5), QPointF(21, 7.5))
        p.drawLine(QPointF(3, 20.5), QPointF(21, 20.5))
        _arrow(p, 12, 10, 12, 17.5, 3.4)
    elif name == "layout":
        p.drawRoundedRect(QRectF(3, 4, 18, 16), 1.8, 1.8)
        p.drawLine(QPointF(3, 13), QPointF(21, 13))
    elif name == "settings":
        p.drawEllipse(QRectF(8.5, 8.5, 7, 7))
        for i in range(8):
            a = i * math.pi / 4
            p.drawLine(QPointF(12 + 6.5 * math.cos(a), 12 + 6.5 * math.sin(a)),
                       QPointF(12 + 9 * math.cos(a), 12 + 9 * math.sin(a)))
    elif name == "open_external":
        p.drawPolyline(QPolygonF([QPointF(11, 4.5), QPointF(4.5, 4.5), QPointF(4.5, 19.5), QPointF(19.5, 19.5),
                                  QPointF(19.5, 13)]))
        _arrow(p, 11, 13, 20, 4, 4)
    else:
        p.drawRect(QRectF(4, 4, 16, 16))


def _draw_checked_badge(p: QPainter) -> None:
    """Small green 'on' badge with a check mark, bottom-right (marks a checked menu option)."""
    p.save()
    p.setCompositionMode(QPainter.CompositionMode_Clear)  # Cut the icon around the badge so it stays legible.
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0))
    p.drawEllipse(QRectF(10.6, 10.6, 13.4, 13.4))
    p.setCompositionMode(QPainter.CompositionMode_SourceOver)
    p.setBrush(QColor(GREEN))
    p.drawEllipse(QRectF(12, 12, 12, 12))
    p.setPen(_pen(QColor("#FFFFFF"), 2.0))
    p.setBrush(Qt.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(14.8, 18.2), QPointF(17, 20.4), QPointF(21.2, 15.6)]))
    p.restore()


def make_icon(name: str, color: str, exact_color: bool = False, disabled_color: str | None = None,
              checked: bool = False) -> QIcon:
    """
    Draws an icon. Pause/Resume/Cancel keep their semantic colors unless 'exact_color' is set (icons painted
    on colored buttons are white). 'disabled_color' adds explicit pixmaps for the disabled state. 'checked'
    adds the badge that marks a checked menu option (Qt draws no check mark for menu items with an icon).
    """
    icon = QIcon()
    modes = [(QIcon.Normal, QColor(color if exact_color else SEMANTIC_COLORS.get(name, color)))]
    if disabled_color:
        modes.append((QIcon.Disabled, QColor(disabled_color)))
    for mode, qcolor in modes:
        for size in ICON_SIZES:
            for ratio in (1, 2):
                pix = QPixmap(size * ratio, size * ratio)
                pix.setDevicePixelRatio(ratio)
                pix.fill(Qt.transparent)
                p = QPainter(pix)
                p.setRenderHint(QPainter.Antialiasing)
                p.scale(size / 24.0, size / 24.0)
                draw(name, p, qcolor)
                if checked:
                    _draw_checked_badge(p)
                p.end()
                icon.addPixmap(pix, mode)
    return icon


class IconProvider:
    """Caches icons per theme color."""

    def __init__(self) -> None:
        self.color = "#C9D1D9"
        self.disabled_color = "#5F656D"
        self._cache: dict[tuple, QIcon] = {}

    def set_color(self, color: str, disabled_color: str | None = None) -> None:
        self.color = color
        if disabled_color:
            self.disabled_color = disabled_color

    def get(self, name: str, checked: bool = False) -> QIcon:
        key = (name, self.color, checked)
        if key not in self._cache:
            self._cache[key] = make_icon(name, self.color, checked=checked)
        return self._cache[key]

    def on_colored_button(self, name: str) -> QIcon:
        """White icon for buttons with a colored background, muted when the button is disabled."""
        key = (name, "on-color", self.disabled_color)
        if key not in self._cache:
            self._cache[key] = make_icon(name, ON_COLOR_ICON, exact_color=True, disabled_color=self.disabled_color)
        return self._cache[key]


ICONS = IconProvider()

# ==============================================================================
# INDICATOR IMAGES FOR STYLE SHEETS
# ==============================================================================
_ui_dir: Path | None = None
SEARCH_PREFIX = "asgui"


def ui_image_dir() -> Path:
    """Temporary folder registered as the 'asgui:' style-sheet search path."""
    global _ui_dir
    if _ui_dir is None:
        _ui_dir = Path(tempfile.mkdtemp(prefix="AudioSimilarityGrouper-ui-"))
        atexit.register(shutil.rmtree, _ui_dir, True)
        QDir.addSearchPath(SEARCH_PREFIX, str(_ui_dir))
    return _ui_dir


def _save(name: str, size: int, painter_fn) -> None:
    for ratio, suffix in ((1, ""), (2, "@2x")):
        pix = QPixmap(size * ratio, size * ratio)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(ratio, ratio)
        painter_fn(p)
        p.end()
        pix.save(str(ui_image_dir() / f"{name}{suffix}.png"))


def generate_indicators(prefix: str, c: dict) -> None:
    """Writes checkbox / radio / arrow images for one theme ('dark' or 'light')."""
    def box(fill, border, check=None):
        def fn(p: QPainter):
            p.setPen(QPen(QColor(border), 1.2))
            p.setBrush(QColor(fill))
            p.drawRoundedRect(QRectF(0.8, 0.8, 14.4, 14.4), 3, 3)
            if check:
                p.setPen(_pen(QColor(check), 2.0))
                p.drawPolyline(QPolygonF([QPointF(4, 8.2), QPointF(6.8, 11), QPointF(12, 5.2)]))
        return fn

    def radio(fill, border, dot=None):
        def fn(p: QPainter):
            p.setPen(QPen(QColor(border), 1.2))
            p.setBrush(QColor(fill))
            p.drawEllipse(QRectF(0.8, 0.8, 14.4, 14.4))
            if dot:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(dot))
                p.drawEllipse(QRectF(4.5, 4.5, 7, 7))
        return fn

    def arrow(direction, color):
        def fn(p: QPainter):
            p.setPen(_pen(QColor(color), 1.8))
            pts = {"up": [(3, 10), (8, 5), (13, 10)], "down": [(3, 6), (8, 11), (13, 6)],
                   "left": [(10, 3), (5, 8), (10, 13)], "right": [(6, 3), (11, 8), (6, 13)]}[direction]
            p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))
        return fn

    def menu_check(color):
        def fn(p: QPainter):
            p.setPen(_pen(QColor(color), 2.0))
            p.drawPolyline(QPolygonF([QPointF(3, 8.5), QPointF(6.5, 12), QPointF(13, 4.5)]))
        return fn

    def menu_dot(color):
        def fn(p: QPainter):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawEllipse(QRectF(5, 5, 6, 6))
        return fn

    _save(f"{prefix}_check_off", 16, box(c["base"], c["indicator_border"]))
    _save(f"{prefix}_check_off_hover", 16, box(c["base"], c["accent"]))
    _save(f"{prefix}_check_on", 16, box(c["accent"], c["accent"], "#FFFFFF"))
    _save(f"{prefix}_check_off_disabled", 16, box(c["button_pressed"], c["disabled"]))
    _save(f"{prefix}_check_on_disabled", 16, box(c["disabled"], c["disabled"], c["base"]))
    _save(f"{prefix}_radio_off", 16, radio(c["base"], c["indicator_border"]))
    _save(f"{prefix}_radio_off_hover", 16, radio(c["base"], c["accent"]))
    _save(f"{prefix}_radio_on", 16, radio(c["base"], c["accent"], c["accent"]))
    _save(f"{prefix}_radio_off_disabled", 16, radio(c["button_pressed"], c["disabled"]))
    _save(f"{prefix}_radio_on_disabled", 16, radio(c["button_pressed"], c["disabled"], c["disabled"]))
    for d in ("up", "down", "left", "right"):
        _save(f"{prefix}_arrow_{d}", 16, arrow(d, c["text"]))
        _save(f"{prefix}_arrow_{d}_disabled", 16, arrow(d, c["disabled"]))
    _save(f"{prefix}_menu_check", 16, menu_check(c["text"]))
    _save(f"{prefix}_menu_dot", 16, menu_dot(c["text"]))
