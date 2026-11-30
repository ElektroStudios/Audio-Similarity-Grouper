"""Application entry point: QApplication setup, icon, locale, signal handling and main window."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QLocale, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from . import APP_NAME, APP_ORGANIZATION, APP_VERSION
from .settings import app_base_dir, default_settings_path, load_settings

ICON_RELATIVE_PATH = Path("assets") / "app_icon.ico"


def resource_path(relative: Path) -> Path:
    """Resolves a bundled resource both in development and inside a PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", app_base_dir()))
    return base / relative


def draw_fallback_icon(size: int = 256) -> QPixmap:
    """Paints a minimalist app icon (rounded square with equalizer bars) when no .ico is available."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(QPointF(0, 0), QPointF(size, size))
    grad.setColorAt(0.0, QColor("#2b7fd4"))
    grad.setColorAt(1.0, QColor("#7b3fd4"))
    p.setPen(Qt.NoPen)
    p.setBrush(grad)
    p.drawRoundedRect(QRectF(size * 0.04, size * 0.04, size * 0.92, size * 0.92), size * 0.2, size * 0.2)
    heights = (0.35, 0.6, 0.85, 0.5, 0.7)
    bar_w = size * 0.11
    gap = size * 0.045
    x = (size - (len(heights) * bar_w + (len(heights) - 1) * gap)) / 2
    p.setBrush(QColor("#ffffff"))
    for h in heights:
        bh = size * 0.62 * h
        p.drawRoundedRect(QRectF(x, size * 0.81 - bh, bar_w, bh), bar_w * 0.35, bar_w * 0.35)
        x += bar_w + gap
    p.end()
    return pix


def load_app_icon() -> QIcon:
    ico = resource_path(ICON_RELATIVE_PATH)
    if ico.is_file():
        icon = QIcon(str(ico))
        if not icon.isNull():
            return icon
    icon = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(draw_fallback_icon(s))
    return icon


def install_signal_handlers(window) -> QTimer:
    """Routes SIGINT/SIGTERM to the window's safe-shutdown flow (same as clicking the 'X')."""
    def handler(signum, _frame):
        QTimer.singleShot(0, window.request_signal_close)

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover - not main thread
                pass
    # Let the Python interpreter run periodically so signal handlers fire inside the Qt loop.
    pump = QTimer(window)
    pump.timeout.connect(lambda: None)
    pump.start(250)
    return pump


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if os.name == "nt":
        try:
            import ctypes
            # Version-independent ID: a pinned taskbar shortcut keeps grouping with the app after updates.
            shell32 = ctypes.WinDLL("shell32")  # type: ignore[attr-defined]
            shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
            shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
            shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_ORGANIZATION}.AudioSimilarityGrouper")
        except (AttributeError, OSError):
            pass

    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))  # '12,986' thousands separators.
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setQuitOnLastWindowClosed(False)  # Needed for minimize-to-tray; we quit explicitly.
    icon = load_app_icon()
    app.setWindowIcon(icon)

    from .gui.main_window import MainWindow  # Imported after QApplication exists.

    settings_path = default_settings_path()
    window = MainWindow(load_settings(settings_path), settings_path, app_icon=icon)
    window.destroyed.connect(app.quit)
    install_signal_handlers(window)
    window.show()

    def on_last_close():
        if not window.isVisible() and not window.tray.isVisible():
            app.quit()
    app.lastWindowClosed.connect(on_last_close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
