"""Reusable widgets: drag & drop folder field, activity log, numeric table items, bar delegate, dialogs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QIcon, QPainter, QTextCharFormat, QTextCursor,
                           QValidator)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
                               QStyledItemDelegate, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)

from .. import APP_ARCHITECTURE, APP_AUTHOR, APP_DESCRIPTION, APP_NAME, APP_URL, APP_VERSION
from ..formatting import sentence_lines, single_line
from ..platform_utils import package_version
from ..settings import strip_invalid_folder_name_chars
from .icons import ICONS
from .themes import LOG_COLORS




def format_tooltip(text: str) -> str:
    """Long tooltips get one sentence per line: breaks only ever follow a period, never split a sentence."""
    return sentence_lines(text)


def dropped_folder(mime) -> str | None:
    """Returns the first local directory in a drag & drop payload, or None."""
    if mime is None or not mime.hasUrls():
        return None
    for url in mime.urls():
        if url.isLocalFile():
            p = Path(url.toLocalFile())
            if p.is_dir():
                return str(p)
    return None


class ItemViewTooltipFilter(QObject):
    """
    Keeps the general tooltip of a list or table visible over items that have no tooltip of their own.
    Without it, Qt hides the tooltip over such an item and the widget shows it again, so it vanishes almost
    instantly. Install it on the view's viewport.
    """

    def eventFilter(self, obj, event) -> bool:
        if event.type() != QEvent.ToolTip:
            return False
        view = obj.parent()
        if not isinstance(view, QAbstractItemView):
            return False
        index = view.indexAt(event.pos())
        if not index.isValid() or index.data(Qt.ToolTipRole):
            return False  # Qt shows the item's own tooltip (or the widget's, outside any item).
        tip = view.toolTip()
        if tip:
            QToolTip.showText(event.globalPos(), tip, view.viewport(), view.visualRect(index))
        else:
            QToolTip.hideText()
        return True


class ElidedLabel(QLabel):
    """
    Single-line label that shrinks with an ellipsis ('...') when space runs out, instead of pushing its
    neighbours out of view, and never below the width of 'minimum_text'. text() always returns the full text.
    """

    def __init__(self, text: str = "", minimum_text: str = "", parent=None):
        super().__init__(text, parent)
        self.minimum_text = minimum_text
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        margins = self.contentsMargins()
        extra = margins.left() + margins.right() + 2 * self.margin() + 4
        # Room for the minimum text PLUS the ellipsis that eliding a longer text adds after it.
        metrics = self.fontMetrics()
        width = (metrics.horizontalAdvance(self.minimum_text) + metrics.horizontalAdvance("…") + extra
                 if self.minimum_text else extra)
        return QSize(min(width, super().sizeHint().width()), hint.height())

    def displayed_text(self) -> str:
        """The text as currently painted (elided when the label is narrower than its text)."""
        return self.fontMetrics().elidedText(self.text(), Qt.ElideRight, max(0, self.contentsRect().width()
                                                                             - 2 * self.margin()))

    def is_elided(self) -> bool:
        return self.displayed_text() != self.text()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        rect = self.contentsRect().adjusted(self.margin(), self.margin(), -self.margin(), -self.margin())
        self.style().drawItemText(painter, rect, int(self.alignment() | Qt.AlignVCenter), self.palette(),
                                  self.isEnabled(), self.displayed_text(), self.foregroundRole())


class FolderNameValidator(QValidator):
    """Silently drops the characters Windows does not allow in folder names, whether typed or pasted."""

    def validate(self, text: str, pos: int):
        clean = strip_invalid_folder_name_chars(text)
        if clean != text:
            pos = max(0, pos - (len(text) - len(clean)))
        return QValidator.Acceptable, clean, pos


class FolderLineEdit(QLineEdit):
    """QLineEdit accepting native folder drag & drop with a visual highlight while dragging."""
    folderDropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setProperty("dragActive", False)

    def set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):
        if dropped_folder(event.mimeData()):
            self.set_drag_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if dropped_folder(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self.set_drag_active(False)
        folder = dropped_folder(event.mimeData())
        if folder:
            self.setText(folder)
            self.folderDropped.emit(folder)
            event.acceptProposedAction()
        else:
            event.ignore()


class NumericTableItem(QTableWidgetItem):
    """Table item that sorts by a numeric sort key (Qt.UserRole) instead of its display text."""

    def __init__(self, text: str, sort_value: float):
        super().__init__(text)
        self.setData(Qt.UserRole, float(sort_value))
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setFlags(self.flags() & ~Qt.ItemIsEditable)

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is not None and b is not None:
            return float(a) < float(b)
        return super().__lt__(other)


def text_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


class SilhouetteBarDelegate(QStyledItemDelegate):
    """Paints a horizontal bar proportional to the Silhouette score stored in Qt.UserRole."""

    def __init__(self, parent=None, max_value: float = 0.25):
        super().__init__(parent)
        self.max_value = max_value

    def paint(self, painter: QPainter, option, index):
        super().paint(painter, option, index)
        value = index.data(Qt.UserRole)
        if value is None:
            return
        frac = max(0.0, min(1.0, float(value) / self.max_value)) if self.max_value > 0 else 0.0
        r: QRect = option.rect.adjusted(4, 5, -4, -5)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(127, 127, 127, 60))
        painter.drawRoundedRect(r, 3, 3)
        if frac > 0:
            fill = QRect(r.left(), r.top(), max(2, int(r.width() * frac)), r.height())
            painter.setBrush(QColor("#2EA043") if frac >= 0.66 else QColor("#3D8FD6"))
            painter.drawRoundedRect(fill, 3, 3)
        painter.restore()


class StateProgressBar(QProgressBar):
    """Progress bar that keeps its value when a task ends and changes color by state."""

    def set_state(self, state: str) -> None:
        if self.property("state") != state:
            self.setProperty("state", state)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()


class LogView(QWidget):
    """Activity log: level colors, unlimited length, auto-scroll that never scrolls horizontally, filters."""
    saveRequested = Signal()
    autoScrollChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries: list[tuple[str, str, str]] = []  # (timestamp, level, message)
        self.is_dark = True
        self._formats: dict[str, QTextCharFormat] = {}

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        title = QLabel("<b>Activity Log</b>")
        self.chk_autoscroll = QCheckBox("Auto-Scroll")
        self.chk_autoscroll.setChecked(True)
        self.chk_autoscroll.setToolTip("Keep the newest line visible as new lines arrive.")
        self.cmb_filter = QComboBox()
        self.cmb_filter.addItems(["All Messages", "Warnings and Errors"])
        self.cmb_filter.setToolTip("Show every message, or only warnings and errors.")
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Search the activity log...")
        self.txt_search.setClearButtonEnabled(True)
        self.txt_search.setToolTip("Show only the lines that contain this text (not case-sensitive).")
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Remove every line from the activity log.")
        self.btn_copy = QPushButton("Copy All")
        self.btn_copy.setToolTip("Copy all visible lines to the clipboard.")
        self.btn_save = QPushButton("Save Log...")
        self.btn_save.setToolTip("Save the complete activity log to a text file.")
        for b, icon in ((self.btn_clear, "clear"), (self.btn_copy, "log"), (self.btn_save, "export")):
            b.setIcon(ICONS.get(icon))
            b.setProperty("iconName", icon)
        bar.addWidget(title)
        bar.addSpacing(10)
        bar.addWidget(self.chk_autoscroll)
        bar.addWidget(self.cmb_filter)
        bar.addWidget(self.txt_search, 1)
        bar.addWidget(self.btn_clear)
        bar.addWidget(self.btn_copy)
        bar.addWidget(self.btn_save)

        self.view = QPlainTextEdit()
        self.view.setObjectName("activityLog")
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(0)  # Unlimited lines.
        self.view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.view.document().setUndoRedoEnabled(False)  # A read-only log must not keep an undo history.
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setStyleHint(QFont.Monospace)
        self.view.setFont(font)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar)
        layout.addWidget(self.view)

        self._search_timer = QTimer(self, singleShot=True, interval=250)
        self._search_timer.timeout.connect(self.rebuild)
        self.txt_search.textChanged.connect(lambda _: self._search_timer.start())
        self.cmb_filter.currentIndexChanged.connect(lambda _: self.rebuild())
        self.chk_autoscroll.toggled.connect(self._on_autoscroll_toggled)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_copy.clicked.connect(self.copy_all)
        self.btn_save.clicked.connect(self.saveRequested.emit)
        self._build_formats()

    # ------------------------------------------------------------------
    @property
    def auto_scroll(self) -> bool:
        return self.chk_autoscroll.isChecked()

    def set_auto_scroll(self, value: bool) -> None:
        self.chk_autoscroll.setChecked(bool(value))

    def _on_autoscroll_toggled(self, checked: bool) -> None:
        self.autoScrollChanged.emit(checked)
        if checked:
            self.scroll_to_last_line()

    def _build_formats(self) -> None:
        colors = LOG_COLORS[self.is_dark]
        self._formats = {}
        for level, color in colors.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self._formats[level] = fmt
        ts = QTextCharFormat()
        ts.setForeground(QColor("#8A9098" if self.is_dark else "#6A727C"))
        self._formats["timestamp"] = ts

    def set_dark(self, is_dark: bool) -> None:
        self.is_dark = is_dark
        self._build_formats()
        self.rebuild()

    def _passes(self, level: str, message: str) -> bool:
        if self.cmb_filter.currentIndex() == 1 and level not in ("warn", "error"):
            return False
        needle = self.txt_search.text().strip().lower()
        return not needle or needle in message.lower()

    def _insert(self, cursor: QTextCursor, ts: str, level: str, message: str, first: bool) -> None:
        if not first:
            cursor.insertBlock()
        cursor.insertText(f"{ts}  ", self._formats["timestamp"])
        cursor.insertText(message, self._formats.get(level, self._formats["info"]))

    def append(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        doc = self.view.document()
        cursor = QTextCursor(doc)
        cursor.movePosition(QTextCursor.End)
        cursor.beginEditBlock()
        line = single_line(str(message))  # One entry = one line, always.
        self.entries.append((ts, level, line))
        if self._passes(level, line):
            self._insert(cursor, ts, level, line, doc.isEmpty())
        cursor.endEditBlock()
        if self.auto_scroll:
            self.scroll_to_last_line()

    def scroll_to_last_line(self) -> None:
        """Shows the last line from its FIRST column (never scrolls horizontally to the end of a long line)."""
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.movePosition(QTextCursor.StartOfBlock)
        self.view.setTextCursor(cursor)
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
        self.view.horizontalScrollBar().setValue(0)

    def rebuild(self) -> None:
        self.view.clear()
        cursor = QTextCursor(self.view.document())
        cursor.beginEditBlock()
        first = True
        for ts, lvl, msg in self.entries:
            if self._passes(lvl, msg):
                self._insert(cursor, ts, lvl, msg, first)
                first = False
        cursor.endEditBlock()
        if self.auto_scroll:
            self.scroll_to_last_line()
        else:
            self.view.horizontalScrollBar().setValue(0)

    def clear(self) -> None:
        self.entries.clear()
        self.view.clear()

    def plain_text(self, visible_only: bool = False) -> str:
        rows = [(ts, lvl, msg) for ts, lvl, msg in self.entries if not visible_only or self._passes(lvl, msg)]
        return "\n".join(f"{ts} [{lvl.upper():5}] {msg}" for ts, lvl, msg in rows)

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.plain_text(visible_only=True))


class CountdownDialog(QDialog):
    """Cancelable countdown before a power action (e.g. shut down in 60 seconds)."""

    def __init__(self, action_label: str, seconds: int = 60, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{action_label} Pending")
        self.remaining = int(seconds)
        self.total = int(seconds)
        self.action_label = action_label
        self.label = QLabel()
        self.bar = QProgressBar()
        self.bar.setRange(0, self.total)
        self.bar.setFormat("%v seconds")
        buttons = QDialogButtonBox()
        self.btn_now = buttons.addButton(f"{action_label} Now", QDialogButtonBox.AcceptRole)
        self.btn_cancel = buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        self.btn_cancel.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        layout.addWidget(buttons)
        self.timer = QTimer(self, interval=1000)
        self.timer.timeout.connect(self._tick)
        self._refresh()
        self.timer.start()

    def _refresh(self) -> None:
        self.label.setText(f"All tasks finished.<br>Action: <b>{self.action_label}</b> in "
                           f"<b>{self.remaining:,}</b> second(s).<br><br>Click <b>Cancel</b> to abort.")
        self.bar.setValue(self.remaining)

    def _tick(self) -> None:
        self.remaining -= 1
        self._refresh()
        if self.remaining <= 0:
            self.timer.stop()
            self.accept()


class AboutDialog(QDialog):
    """About box: name, version, architecture, author, project link and library versions."""
    LIBRARIES = (("PySide6", "PySide6", "PySide6 (Qt 6)"), ("onnxruntime", "onnxruntime", "ONNX Runtime"),
                 ("tensorflow", "tensorflow", "TensorFlow"), ("numpy", "numpy", "NumPy"),
                 ("scikit-learn", "sklearn", "scikit-learn"), ("soundfile", "soundfile", "soundfile (libsndfile)"),
                 ("soxr", "soxr", "soxr"))

    def __init__(self, icon: QIcon, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        logo = QLabel()
        logo.setPixmap(icon.pixmap(72, 72))
        logo.setAlignment(Qt.AlignTop)
        libs = []
        for dist, module, label in self.LIBRARIES:
            version = package_version(dist, module)
            if version:
                libs.append(f"{label} {version}")
        text = QLabel(
            f"<h2 style='margin-bottom:2px'>{APP_NAME}</h2>"
            f"<p style='margin-top:0'>Version {APP_VERSION} ({APP_ARCHITECTURE})</p>"
            f"<p>{APP_DESCRIPTION}</p>"
            f"<p><b>Author:</b> {APP_AUTHOR}<br>"
            f"<b>Project page:</b> <a href='{APP_URL}'>{APP_URL}</a></p>"
            f"<p><b>Libraries:</b><br>{'<br>'.join(libs)}</p>"
            f"<p><b>Model:</b> YAMNet by Google (Apache License 2.0)</p>")
        text.setWordWrap(True)
        text.setTextFormat(Qt.RichText)
        text.setOpenExternalLinks(True)
        text.setTextInteractionFlags(Qt.TextBrowserInteraction)
        text.setMinimumWidth(460)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        row = QHBoxLayout()
        row.addWidget(logo)
        row.addSpacing(12)
        row.addWidget(text, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(buttons)
        self.text_label = text
