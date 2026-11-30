"""Dark / Light themes: QPalette + complete style sheet with real indicator and arrow images."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

from .icons import AMBER, GREEN, ICONS, RED, SEARCH_PREFIX, generate_indicators

DARK = {
    "name": "dark", "window": "#1F2124", "base": "#26282C", "alt": "#2B2E32", "text": "#E1E4E8", "muted": "#8B9198", "dim_text": "#8B9198",
    "button": "#2F3237", "button_hover": "#3A3E44", "button_pressed": "#24272B", "border": "#454A52",
    "indicator_border": "#7A818B", "accent": "#3D8FD6", "accent_text": "#FFFFFF", "disabled": "#5F656D",
    "tooltip": "#33363B", "selection": "#2F6AA3", "selection_text": "#FFFFFF", "header": "#2A2D31",
    "scroll_track": "#24272B", "scroll_handle": "#50565F", "scroll_handle_hover": "#6A717B",
    "log_base": "#1B1D20", "icon": "#C9D1D9",
    "banner_bg": "#4D3300", "banner_fg": "#FFE0A3", "banner_border": "#A66A00",
}
LIGHT = {
    "name": "light", "window": "#E3E6EA", "base": "#EFF1F4", "alt": "#E8EBEF", "text": "#1C2128", "muted": "#59626D", "dim_text": "#7D8590",
    "button": "#E9ECF0", "button_hover": "#DAE1EA", "button_pressed": "#CBD4DF", "border": "#A9B1BC",
    "indicator_border": "#6E7782", "accent": "#1F6FC0", "accent_text": "#FFFFFF", "disabled": "#9AA2AC",
    "tooltip": "#F4F1E2", "selection": "#BDD5F0", "selection_text": "#101418", "header": "#D9DDE3",
    "scroll_track": "#D5DAE0", "scroll_handle": "#8F98A4", "scroll_handle_hover": "#6F7884",
    "log_base": "#E9ECEF", "icon": "#3A4450",
    "banner_bg": "#F6E7C1", "banner_fg": "#5A3C00", "banner_border": "#C99A2E",
}

LOG_COLORS = {
    True: {"info": "#6CC4F5", "ok": "#7DC383", "warn": "#E8C15A", "error": "#F07067", "debug": "#9AA0A6"},
    False: {"info": "#0B5E9E", "ok": "#1F6B2A", "warn": "#8A5A00", "error": "#B3261E", "debug": "#4F565E"},
}
STATE_COLORS = {"running": None, "done": GREEN, "paused": AMBER, "cancelled": AMBER, "error": RED}


def system_prefers_dark() -> bool:
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:  # pragma: no cover - Qt < 6.5
        return False


def resolve_is_dark(theme: str) -> bool:
    if theme == "Dark":
        return True
    if theme == "Light":
        return False
    return system_prefers_dark()


def build_palette(c: dict) -> QPalette:
    pal = QPalette()
    roles = {
        QPalette.Window: c["window"], QPalette.WindowText: c["text"], QPalette.Base: c["base"],
        QPalette.AlternateBase: c["alt"], QPalette.ToolTipBase: c["tooltip"], QPalette.ToolTipText: c["text"],
        QPalette.Text: c["text"], QPalette.Button: c["button"], QPalette.ButtonText: c["text"],
        QPalette.BrightText: RED, QPalette.Highlight: c["selection"], QPalette.HighlightedText: c["selection_text"],
        QPalette.Link: c["accent"], QPalette.PlaceholderText: c["muted"], QPalette.Light: c["button_hover"],
        QPalette.Midlight: c["button"], QPalette.Mid: c["border"], QPalette.Dark: c["border"],
        QPalette.Shadow: "#000000",
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(c["disabled"]))
    return pal


def _tinted(hex_color: str, alpha: int) -> str:
    q = QColor(hex_color)
    return f"rgba({q.red()}, {q.green()}, {q.blue()}, {alpha})"


def build_qss(c: dict) -> str:
    n = c["name"]
    img = lambda key: f"url({SEARCH_PREFIX}:{n}_{key}.png)"  # noqa: E731
    colored_buttons = ""
    for obj, color in (("primaryButton", c["accent"]), ("pauseButton", AMBER), ("resumeButton", GREEN),
                       ("cancelButton", RED)):
        # All-in-One keeps its original disabled look (neutral background, blue border).
        disabled_bg = c["button_pressed"] if obj == "primaryButton" else _tinted(color, 40)
        disabled_border = color if obj == "primaryButton" else _tinted(color, 90)
        colored_buttons += f"""
QPushButton#{obj} {{ background: {color}; color: #FFFFFF; border: 1px solid {color}; font-weight: bold; }}
QPushButton#{obj}:hover {{ background: {QColor(color).lighter(110).name()}; }}
QPushButton#{obj}:pressed {{ background: {QColor(color).darker(115).name()}; }}
QPushButton#{obj}:disabled {{ background: {disabled_bg}; color: {c['disabled']}; border: 1px solid {disabled_border}; }}"""
    return f"""
QWidget {{ color: {c['text']}; }}
QMainWindow, QDialog {{ background: {c['window']}; }}
QToolTip {{ background: {c['tooltip']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 5px; }}
QMenuBar {{ background: {c['window']}; border-bottom: 1px solid {c['border']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['button_hover']}; }}
QMenu {{ background: {c['base']}; border: 1px solid {c['border']}; padding: 4px 0; }}
QMenu::item {{ padding: 5px 28px 5px 30px; }}
QMenu::item:selected {{ background: {c['selection']}; color: {c['selection_text']}; }}
QMenu::item:disabled {{ color: {c['disabled']}; }}
QMenu::icon {{ padding-left: 8px; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 10px; }}
QMenu::indicator {{ width: 16px; height: 16px; padding-left: 8px; }}
QMenu::indicator:non-exclusive:checked {{ image: {img('menu_check')}; }}
QMenu::indicator:exclusive:checked {{ image: {img('menu_dot')}; }}
QMenu::right-arrow {{ image: {img('arrow_right')}; width: 12px; height: 12px; padding-right: 6px; }}
QToolBar {{ background: {c['window']}; border: none; border-bottom: 1px solid {c['border']}; spacing: 2px; padding: 3px; }}
QToolBar::separator {{ background: {c['border']}; width: 1px; margin: 6px 5px; }}
QToolButton {{ padding: 4px 6px; border: 1px solid transparent; border-radius: 4px; }}
QToolButton:hover {{ background: {c['button_hover']}; border-color: {c['border']}; }}
QToolButton:pressed, QToolButton:checked {{ background: {c['button_pressed']}; }}
QToolButton:disabled {{ color: {c['disabled']}; }}
QPushButton {{ background: {c['button']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 5px 12px; }}
QPushButton:hover {{ background: {c['button_hover']}; }}
QPushButton:pressed {{ background: {c['button_pressed']}; }}
QPushButton:disabled {{ color: {c['disabled']}; background: {c['window']}; }}
{colored_buttons}
QLineEdit, QSpinBox, QComboBox, QPlainTextEdit, QListWidget, QTableView, QTableWidget {{
    background: {c['base']}; border: 1px solid {c['border']}; border-radius: 3px;
    selection-background-color: {c['selection']}; selection-color: {c['selection_text']}; }}
QLineEdit, QSpinBox, QComboBox {{ padding: 3px 5px; min-height: 18px; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {c['accent']}; }}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: {c['disabled']}; background: {c['window']}; }}
QLineEdit[dragActive="true"] {{ border: 2px dashed {c['accent']}; background: {c['button_hover']}; }}
QPlainTextEdit#activityLog {{ background: {c['log_base']}; }}
QSpinBox {{ padding-right: 20px; }}
QSpinBox::up-button, QSpinBox::down-button {{ subcontrol-origin: border; width: 18px; background: {c['button']};
    border-left: 1px solid {c['border']}; }}
QSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 3px; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 3px;
    border-top: 1px solid {c['border']}; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {c['button_hover']}; }}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {{ background: {c['button_pressed']}; }}
QSpinBox::up-arrow {{ image: {img('arrow_up')}; width: 10px; height: 10px; }}
QSpinBox::down-arrow {{ image: {img('arrow_down')}; width: 10px; height: 10px; }}
QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off {{ image: {img('arrow_up_disabled')}; }}
QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off {{ image: {img('arrow_down_disabled')}; }}
QComboBox {{ padding-right: 24px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 22px;
    border-left: 1px solid {c['border']}; }}
QComboBox::down-arrow {{ image: {img('arrow_down')}; width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: {img('arrow_down_disabled')}; }}
QComboBox QAbstractItemView {{ background: {c['base']}; border: 1px solid {c['border']};
    selection-background-color: {c['selection']}; selection-color: {c['selection_text']}; }}
QCheckBox, QRadioButton {{ spacing: 7px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QCheckBox::indicator:unchecked {{ image: {img('check_off')}; }}
QCheckBox::indicator:unchecked:hover {{ image: {img('check_off_hover')}; }}
QCheckBox::indicator:checked {{ image: {img('check_on')}; }}
QCheckBox::indicator:unchecked:disabled {{ image: {img('check_off_disabled')}; }}
QCheckBox::indicator:checked:disabled {{ image: {img('check_on_disabled')}; }}
QRadioButton::indicator:unchecked {{ image: {img('radio_off')}; }}
QRadioButton::indicator:unchecked:hover {{ image: {img('radio_off_hover')}; }}
QRadioButton::indicator:checked {{ image: {img('radio_on')}; }}
QRadioButton::indicator:unchecked:disabled {{ image: {img('radio_off_disabled')}; }}
QRadioButton::indicator:checked:disabled {{ image: {img('radio_on_disabled')}; }}
QCheckBox:disabled, QRadioButton:disabled, QLabel:disabled {{ color: {c['disabled']}; }}
QHeaderView::section {{ background: {c['header']}; border: none; border-right: 1px solid {c['border']};
    border-bottom: 1px solid {c['border']}; padding: 4px 6px; }}
QTableView {{ gridline-color: {c['border']}; alternate-background-color: {c['alt']}; }}
QTableCornerButton::section {{ background: {c['header']}; border: none; }}
QTabWidget::pane {{ border: 1px solid {c['border']}; top: -1px; }}
QTabBar::tab {{ background: {c['button']}; border: 1px solid {c['border']}; padding: 6px 14px; margin-right: 2px;
    border-top-left-radius: 4px; border-top-right-radius: 4px; }}
QTabBar::tab:selected {{ background: {c['window']}; border-bottom-color: {c['window']}; font-weight: bold; }}
QTabBar::tab:hover:!selected {{ background: {c['button_hover']}; }}
QGroupBox {{ border: 1px solid {c['border']}; border-radius: 5px; margin-top: 12px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {c['accent']}; font-weight: bold; }}
QProgressBar {{ border: 1px solid {c['border']}; border-radius: 3px; background: {c['base']}; text-align: center;
    min-height: 20px; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 2px; }}
QProgressBar[state="done"]::chunk {{ background: {GREEN}; }}
QProgressBar[state="paused"]::chunk, QProgressBar[state="cancelled"]::chunk {{ background: {AMBER}; }}
QProgressBar[state="error"]::chunk {{ background: {RED}; }}
QScrollBar:vertical {{ background: {c['scroll_track']}; width: 15px; margin: 15px 0 15px 0; border: none; }}
QScrollBar:horizontal {{ background: {c['scroll_track']}; height: 15px; margin: 0 15px 0 15px; border: none; }}
QScrollBar::handle:vertical {{ background: {c['scroll_handle']}; min-height: 28px; border-radius: 4px; margin: 2px 3px; }}
QScrollBar::handle:horizontal {{ background: {c['scroll_handle']}; min-width: 28px; border-radius: 4px; margin: 3px 2px; }}
QScrollBar::handle:hover {{ background: {c['scroll_handle_hover']}; }}
QScrollBar::add-line:vertical {{ subcontrol-origin: margin; subcontrol-position: bottom; height: 15px;
    background: {c['scroll_track']}; }}
QScrollBar::sub-line:vertical {{ subcontrol-origin: margin; subcontrol-position: top; height: 15px;
    background: {c['scroll_track']}; }}
QScrollBar::add-line:horizontal {{ subcontrol-origin: margin; subcontrol-position: right; width: 15px;
    background: {c['scroll_track']}; }}
QScrollBar::sub-line:horizontal {{ subcontrol-origin: margin; subcontrol-position: left; width: 15px;
    background: {c['scroll_track']}; }}
QScrollBar::add-line:hover, QScrollBar::sub-line:hover {{ background: {c['button_hover']}; }}
QScrollBar::up-arrow:vertical {{ image: {img('arrow_up')}; width: 9px; height: 9px; }}
QScrollBar::down-arrow:vertical {{ image: {img('arrow_down')}; width: 9px; height: 9px; }}
QScrollBar::left-arrow:horizontal {{ image: {img('arrow_left')}; width: 9px; height: 9px; }}
QScrollBar::right-arrow:horizontal {{ image: {img('arrow_right')}; width: 9px; height: 9px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QSplitter::handle {{ background: {c['border']}; }}
QSplitter::handle:vertical {{ height: 4px; }}
QSplitter::handle:hover {{ background: {c['accent']}; }}
QStatusBar {{ background: {c['header']}; border-top: 1px solid {c['border']}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ padding: 0 5px; border-left: 1px solid {c['border']}; }}
QStatusBar QLabel#stateLabel {{ border-left: none; }}
QCheckBox[needsFfmpeg="true"] {{ color: {c['dim_text']}; }}
QFrame#warningBanner {{ background: {c['banner_bg']}; border: 1px solid {c['banner_border']}; border-radius: 4px; }}
QFrame#warningBanner QLabel {{ background: transparent; color: {c['banner_fg']}; border: none; }}
QLabel#helpText {{ color: {c['muted']}; }}
QLabel#phaseLabel {{ font-weight: bold; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
"""


def apply_theme(app: QApplication, theme: str) -> bool:
    """Applies the theme to the whole application and returns True if the result is dark."""
    is_dark = resolve_is_dark(theme)
    colors = DARK if is_dark else LIGHT
    generate_indicators(colors["name"], colors)
    ICONS.set_color(colors["icon"], colors["disabled"])
    app.setStyle("Fusion")
    app.setPalette(build_palette(colors))
    app.setStyleSheet(build_qss(colors))
    app.setProperty("asgIsDark", is_dark)
    return is_dark
