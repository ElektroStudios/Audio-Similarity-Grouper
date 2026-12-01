"""GUI tests (pytest-qt, headless). YAMNet is mocked; message boxes never block."""

import csv
import gc
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QLocale, QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QPalette
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QGroupBox, QLabel, QLineEdit, QMenu,
                               QMessageBox, QSpinBox)

from audio_similarity_grouper import APP_AUTHOR, APP_TITLE, APP_URL, APP_VERSION
from audio_similarity_grouper.cache_db import (AudioParams, close_cache_db, get_db_summary, open_cache_db,
                                               read_saved_key_mode, upsert_embedding)
from audio_similarity_grouper.clustering import AutoKResult, rank_auto_k
from audio_similarity_grouper.formatting import format_byte_size
from audio_similarity_grouper.gui import main_window as mw
from audio_similarity_grouper.gui.themes import DARK, LIGHT
from audio_similarity_grouper.gui.widgets import AboutDialog
from audio_similarity_grouper.paths import display_path
from audio_similarity_grouper.settings import load_settings
from audio_similarity_grouper.tasks import AutoKOutcome

TIMEOUT = 30_000


class FakeMessageBox(QMessageBox):
    """Non-blocking QMessageBox replacement that records every dialog."""
    log: list = []

    def exec(self):
        FakeMessageBox.log.append(("exec", self.windowTitle(), self.text()))
        return 0

    @staticmethod
    def critical(parent, title, text, *a, **k):
        FakeMessageBox.log.append(("critical", title, text))
        return QMessageBox.Ok

    @staticmethod
    def warning(parent, title, text, *a, **k):
        FakeMessageBox.log.append(("warning", title, text))
        return QMessageBox.Ok

    @staticmethod
    def information(parent, title, text, *a, **k):
        FakeMessageBox.log.append(("information", title, text))
        return QMessageBox.Ok

    @staticmethod
    def question(parent, title, text, *a, **k):
        FakeMessageBox.log.append(("question", title, text))
        return QMessageBox.Yes


@pytest.fixture
def window(qtbot, settings, tmp_path, monkeypatch, fake_embedder, decoder):
    gc.collect()  # Drop stale wrappers of previous windows before Qt can reuse their addresses.
    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
    FakeMessageBox.log = []
    monkeypatch.setattr(mw, "QMessageBox", FakeMessageBox)
    quits = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quits.append(1)))
    w = mw.MainWindow(settings, tmp_path / "settings.json", embedder_factory=fake_embedder, decoder=decoder)
    w.quits = quits
    qtbot.addWidget(w)
    w.show()
    yield w
    w._next_step = None
    w._pipeline_active = False
    if w.is_busy:
        w.cancel_task()
        qtbot.waitUntil(lambda: not w.is_busy, timeout=TIMEOUT)
    qtbot.wait(20)
    if w.is_busy:
        w.cancel_task()
        qtbot.waitUntil(lambda: not w.is_busy, timeout=TIMEOUT)
    if shiboken6.isValid(w):
        w._force_quit = True
        w.close()


def wait_idle(qtbot, w):
    qtbot.waitUntil(lambda: not w.is_busy and w._next_step is None, timeout=TIMEOUT)
    qtbot.wait(50)
    qtbot.waitUntil(lambda: not w.is_busy, timeout=TIMEOUT)


def dialogs(kind=None):
    return [d for d in FakeMessageBox.log if kind is None or d[0] == kind]


def visible_texts(w):
    """(source, text) of every user-visible caption and tooltip in the window."""
    out = []
    for wdg in w.findChildren(QLabel):
        out.append(("label", wdg.text()))
    for wdg in w.findChildren(QAbstractButton):
        out.append(("button", wdg.text()))
    for wdg in w.findChildren(QGroupBox):
        out.append(("group", wdg.title()))
    for i in range(w.tabs.count()):
        out.append(("tab", w.tabs.tabText(i)))
    for wdg in w.findChildren(QComboBox):
        out += [("combo", wdg.itemText(i)) for i in range(wdg.count())]
    for obj in w.findChildren(QAction):
        out.append(("tooltip", obj.toolTip()))
    for obj in w.findChildren(QAbstractButton) + w.findChildren(QLineEdit) + w.findChildren(QSpinBox) + \
            w.findChildren(QComboBox):
        out.append(("tooltip", obj.toolTip()))
    return out


# ------------------------------------------------------------------ identity, menus, toolbar
def test_title_has_name_version_and_architecture(window):
    assert window.windowTitle() == APP_TITLE
    assert APP_TITLE.startswith(f"Audio Similarity Grouper {APP_VERSION} (") and APP_TITLE.endswith("-bit)")


def test_every_menu_item_has_a_unique_accelerator_and_icons_are_consistent(window):
    for menu in [window.menuBar()] + window.menuBar().findChildren(QMenu):
        letters = []
        for act in menu.actions():
            if act.isSeparator() or menu is window.menu_recent:
                continue
            text = act.text()
            assert re.search(r"&[^&]", text), f"No accelerator: {text!r}"
            letters.append(re.search(r"&([^&])", text).group(1).lower())
        assert len(letters) == len(set(letters)), f"Duplicate accelerators in {menu.title()}: {letters}"


def test_shortcuts_everywhere_except_help_and_theme_and_never_duplicated(window):
    seen = {}
    menus = {m.title(): m for m in window.menuBar().findChildren(QMenu)}
    for title, menu in menus.items():
        if title in ("&Help", "&Theme", "&Recent Folders"):
            continue
        for act in menu.actions():
            if act.isSeparator() or act.menu() is not None:
                continue
            key = act.shortcut().toString()
            assert key, f"No shortcut: {act.text()!r} in {title}"
            assert key not in seen, f"Duplicate shortcut {key}: {act.text()} / {seen[key]}"
            seen[key] = act.text()
    help_actions = [a for a in menus["&Help"].actions()]
    assert help_actions[0].text() == "&About" and help_actions[1].isSeparator()
    assert all(a.shortcut().isEmpty() for a in help_actions)


def test_actions_menu_has_a_separator_after_the_steps(window):
    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&Actions")
    texts = ["---" if a.isSeparator() else a.text() for a in menu.actions()]
    assert texts.index("Step &2: Group Files") + 1 == texts.index("---", texts.index("Step &2: Group Files"))


def test_view_menu_is_grouped_and_tray_items_exist(window):
    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&View")
    texts = ["---" if a.isSeparator() else a.text() for a in menu.actions()]
    assert texts == ["&Theme", "---", "Show Activity &Log", "&Clear Activity Log", "&Auto-Scroll Activity Log",
                     "---", "Show System Tra&y Icon", "&Minimize to System Tray", "---", "&Reset Window Layout"]


def test_toolbar_labels_icons_and_no_theme_buttons(window):
    labels = [a.text() for a in window.toolbar.actions() if not a.isSeparator()]
    assert labels == ["Select Input Folder", "Analyze Files", "Best Folder Count", "Preview", "Group Files",
                      "Pause", "Cancel", "Open Output Folder", "Delete Database"]
    assert all(not a.icon().isNull() for a in window.toolbar.actions() if not a.isSeparator())
    assert "dark" not in window.tb_actions and "light" not in window.tb_actions


def mid_sentence_breaks(text: str) -> list[str]:
    """Line breaks that do not follow the end of a sentence (or a colon / list item / empty line)."""
    bad = []
    lines = text.split("\n")
    for before, after in zip(lines, lines[1:]):
        if not before.strip() or not after.strip() or after.lstrip().startswith(("•", "-", "BEST")):
            continue
        if before.rstrip()[-1] not in ".:!?)" or after.startswith(" "):
            bad.append(f"{before[-40:]!r} | {after[:40]!r}")
    return bad


def test_no_ampersands_no_db_abbreviation_and_line_breaks_only_after_sentences(window):
    for source, text in visible_texts(window):
        plain = text.replace("&&", "")
        if source in ("label", "group", "tab", "combo") or (source == "button" and "&" not in text.replace("&&", "")):
            assert "&" not in plain, f"Literal '&' in {source}: {text!r}"
        assert not re.search(r"\bDB\b", text), f"'DB' abbreviation in {source}: {text!r}"
        if source == "tooltip":
            assert "dB" not in text, f"'dB' in tooltip: {text!r}"
        assert not mid_sentence_breaks(text), f"Line break inside a sentence in {source}: {text!r}"
        assert "(changing these" not in text and " (FFmpeg)" not in text


def test_long_texts_get_one_sentence_per_line_and_short_ones_stay_on_one_line(window):
    tip = window.spin_workers.toolTip()
    assert tip.startswith("Audio files decoded in parallel.\n1 = strictly sequential")
    short = window.chk_backup_enabled.toolTip()
    assert "\n" not in short
    banner = window.findChild(QLabel, "warningBannerText")
    assert banner.text() == ("Changing any setting in this section changes the acoustic fingerprints and requires "
                             "resetting the database.\nYou will always be asked before anything is deleted.")


def test_every_input_widget_has_a_tooltip(window):
    from PySide6.QtWidgets import QAbstractSpinBox
    missing = []
    for cls in (QAbstractButton, QComboBox, QLineEdit, QSpinBox):
        for wdg in window.findChildren(cls):
            parent = wdg.parent()
            if wdg.objectName().startswith("qt_") or isinstance(parent, (QAbstractSpinBox, QComboBox)):
                continue
            if type(parent).__name__ in ("QTabBar", "QToolBar", "QScrollBar", "QDialogButtonBox", "QTableWidget"):
                continue
            if wdg.isVisibleTo(window) and not wdg.toolTip():
                missing.append(f"{type(wdg).__name__}:{getattr(wdg, 'text', lambda: '')()}")
    assert missing == []


def test_minimum_width_keeps_pause_and_cancel_visible(window, qtbot):
    qtbot.waitUntil(lambda: window._min_width_applied, timeout=5000)
    cancel = window.toolbar.widgetForAction(window.tb_actions["cancel"])
    assert window.minimumWidth() >= cancel.geometry().right()


# ------------------------------------------------------------------ themes and persistence
def test_theme_switch_from_view_menu(window):
    app = QApplication.instance()
    window.act_theme["Dark"].trigger()
    assert app.property("asgIsDark") is True and app.palette().color(QPalette.Window) == QColor(DARK["window"])
    window.act_theme["Light"].trigger()
    assert app.property("asgIsDark") is False and window.settings.theme == "Light"
    assert app.palette().color(QPalette.Window) == QColor(LIGHT["window"])
    assert QColor(LIGHT["base"]).lightness() < 250  # The light theme is not pure white.


def test_settings_persistence_roundtrip(window, qtbot, tmp_path, fake_embedder, decoder):
    w = window
    w.chk_ext[".wma"].setChecked(False)
    w.txt_custom_ext.setText("DSF")
    assert w.add_custom_extension()
    w.txt_excluded.setText("Podcasts, Samples")
    w.chk_backup_enabled.setChecked(True)
    w.spin_backup_minutes.setValue(15)
    w.spin_backup_tracks.setValue(2500)
    w._select_data(w.cmb_normalization, "l2")
    w.rb_full.setChecked(True)
    w.rb_auto.setChecked(True)
    w.spin_kmin.setValue(5)
    w.spin_kmax.setValue(40)
    w.spin_kstep.setValue(5)
    w.chk_unattended.setChecked(True)
    w._select_data(w.cmb_output_mode, "m3u8")
    w._select_data(w.cmb_key_mode, "sha256")
    w._select_data(w.cmb_inference, "onnx")
    w.chk_reserve_memory.setChecked(False)
    w.act_show_log.trigger()
    w.act_show_tray.trigger()
    w.set_theme("Dark")
    w.save_settings_now()
    s = load_settings(tmp_path / "settings.json")
    assert ".wma" not in s.enabled_extensions and s.custom_extensions == [".dsf"]
    assert (s.backup_enabled, s.backup_interval_minutes, s.backup_every_tracks) == (True, 15, 2500)
    assert s.normalization == "l2" and s.autok_engine == "full" and s.cluster_mode == "auto"
    assert (s.autok_min, s.autok_max, s.autok_step, s.auto_unattended) == (5, 40, 5, True)
    assert s.output_mode == "m3u8" and s.cache_key_mode == "sha256" and s.inference_engine == "onnx"
    assert s.reserve_inference_memory is False
    assert s.show_log is False and s.show_tray_icon is False and s.theme == "Dark"
    w2 = mw.MainWindow(s, tmp_path / "settings2.json", embedder_factory=fake_embedder, decoder=decoder)
    qtbot.addWidget(w2)
    assert w2.rb_auto.isChecked() and w2.spin_kstep.value() == 5 and w2.cmb_key_mode.currentData() == "sha256"
    assert not w2.act_show_log.isChecked() and w2.log_view.isHidden()
    w2._force_quit = True
    w2.close()


def test_restore_defaults_keeps_theme_and_folders(window):
    w = window
    w.set_theme("Light")
    w.spin_workers.setValue(9)
    w.chk_reserve_memory.setChecked(False)
    w.restore_default_settings()
    assert w.settings.theme == "Light" and w.act_theme["Light"].isChecked()
    assert w.spin_workers.value() == 2 and w.txt_input.text() == w.settings.input_dir != ""
    assert w.chk_reserve_memory.isChecked()
    assert w.cmb_db_collision.currentData() == "disambiguate_size"


# ------------------------------------------------------------------ status bar, labels, controls
def test_status_bar_indicators(window, settings):
    db = settings.effective_cache_db_path
    conn = open_cache_db(db)
    params = AudioParams.from_settings(settings)
    for i in range(1234):
        upsert_embedding(conn, f"t{i}", params, np.zeros(16, np.float32).tobytes())
    close_cache_db(conn)
    window.refresh_status_bar()
    rows, size = get_db_summary(db)
    assert window.lbl_db.text() == f"Database: 1,234 files | {format_byte_size(size)}"
    assert window.lbl_backup.text() == "Automatic Backups: Off"
    window.chk_backup_enabled.setChecked(True)
    window.refresh_status_bar()
    assert window.lbl_backup.text() == "Last Backup: Never"
    window._refresh_memory_label()
    assert window.lbl_memory.text().startswith("Memory Usage: ") and "private" in window.lbl_memory.text()
    window.txt_ffmpeg.setText("/definitely/missing/ffmpeg")
    window.refresh_status_bar()
    assert window.lbl_ffmpeg.text() == "FFmpeg: Not Found"
    assert "1,234 files in the database" in window.lbl_sample_memory.text()


@pytest.mark.parametrize("font_size", [None, 11, 12, 15])
def test_status_bar_priorities_at_every_window_width(window, qtbot, font_size):
    """
    The state, database, memory and FFmpeg indicators always keep their figures readable; when the window is
    too narrow the analysis summary, then the last-backup indicator, are hidden, and they come back when there
    is room again. Measured, not computed, so it holds with any font or DPI scaling (larger fonts simulate
    Windows at 125-150%).
    """
    w = window
    if font_size:
        w.statusBar().setStyleSheet(f"QLabel {{ font-size: {font_size}pt; }}")
    qtbot.waitUntil(lambda: w._min_width_applied, timeout=5000)
    # Long sample texts (the numbers are made up; they only fill the labels).
    w.lbl_memory.setText("Memory Usage: 1.21 GB private | 1.35 GB working set")
    w.lbl_db.setText("Database: 99,999 files | 54.2 MB")
    essential = (w.lbl_state, w.lbl_db, w.lbl_memory, w.lbl_ffmpeg)
    optional = (w.lbl_audio, w.lbl_backup)
    roomy = sum(lbl.sizeHint().width() for lbl in essential + optional) + 300
    def settle():
        for _ in range(3):  # Layout -> fit -> layout: wait until no adjustment is pending, twice in a row.
            qtbot.wait(30)
            qtbot.waitUntil(lambda: not getattr(w, "_status_fit_pending", False), timeout=3000)

    for width in (w.minimumWidth(), 1000, 1260, roomy, w.minimumWidth(), roomy):
        w.resize(width, 800)
        settle()
        sb = w.statusBar()
        assert w.lbl_state.isVisible() and w.lbl_state.displayed_text() == "Ready", width
        squeezed = [lbl for lbl in essential if lbl.width() < lbl.minimumSizeHint().width() - 1]
        if squeezed and font_size:
            # Only the status bar font was enlarged (a real DPI scaling also widens the toolbar, and with it
            # the window's minimum width), so the essential indicators cannot fit: the application must at
            # least have hidden both optional ones. Real scaling is covered by QT_SCALE_FACTOR runs.
            assert not w.lbl_audio.isVisible() and not w.lbl_backup.isVisible(), width
            continue
        for lbl in essential:
            assert lbl.isVisible() and lbl.width() >= lbl.minimumSizeHint().width() - 1, (width, lbl.text())
        for lbl in essential + optional:
            if lbl.isVisible():
                assert lbl.geometry().right() <= sb.width(), (width, lbl.text())
                assert lbl.width() >= lbl.minimumSizeHint().width() - 1, (width, lbl.text())
        assert w.lbl_db.displayed_text().startswith("Database: 99,999 files")  # Figures stay readable.
        assert w.lbl_memory.displayed_text().startswith("Memory Usage: 1.21 GB private")
        assert not (w.lbl_backup.isHidden() and w.lbl_audio.isVisible()), width
    # Plenty of room: everything is shown again, in full.
    assert all(lbl.isVisible() for lbl in essential + optional)
    assert not any(lbl.is_elided() for lbl in (w.lbl_state, w.lbl_db, w.lbl_memory, w.lbl_backup, w.lbl_audio))
    assert w.lbl_audio.text().startswith("Sample: 180 seconds | Silence trim: below 40 decibels")
    assert "Loudness normalization: On" in w.lbl_audio.toolTip()
    w.set_state("Shutting down safely, saving progress...")
    qtbot.wait(60)
    assert w.lbl_state.text() == "Shutting down safely, saving progress..." and not w.lbl_state.is_elided()


def test_autok_range_lives_on_main_tab_with_preview(window):
    w = window
    w.rb_fixed.setChecked(True)
    assert w.spin_k.isEnabled() and not w.spin_kmin.isEnabled() and not w.chk_unattended.isEnabled()
    w.rb_auto.setChecked(True)
    assert not w.spin_k.isEnabled() and all(x.isEnabled() for x in w.autok_widgets)
    w.spin_kmin.setValue(10)
    w.spin_kmax.setValue(20)
    w.spin_kstep.setValue(1)
    assert w.lbl_autok_candidates.text() == ("Will evaluate 11 number(s) of folders: "
                                             "10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20")
    w.spin_kstep.setValue(5)
    assert w.lbl_autok_candidates.text().endswith("3 number(s) of folders: 10, 15, 20")
    widths = {w.spin_kmin.width(), w.spin_kmax.width(), w.spin_kstep.width(), w.spin_k.width()}
    assert len(widths) == 1  # Same width, stacked consistently.


def test_spinboxes_show_thousands_separators_and_units(window):
    window.spin_sample.setValue(5000)
    window.spin_batch.setValue(1024)
    assert window.spin_sample.text() == "5,000 files" and window.spin_batch.text() == "1,024"
    window.spin_sample.setValue(0)
    assert window.spin_sample.text() == "All files (exact)"
    window.spin_trim.setValue(40)
    assert window.spin_trim.text() == "40 decibels"
    assert "≈" in window.lbl_sample_memory.text()


def _fake_outcome():
    rng = np.random.default_rng(3)
    results = [AutoKResult(k, float(rng.uniform(0.01, 0.3)), 20000.0 - k * 1000, 0.5 + k / 10) for k in range(2, 14)]
    ranked, elbow = rank_auto_k(results)
    return AutoKOutcome(results, ranked, elbow, ranked[0].k, True)


def test_autok_table_numeric_sorting_filter_and_apply(window, qtbot):
    w = window
    w._populate_autok(_fake_outcome())
    t = w.tbl_autok
    col = lambda c: [t.item(r, c).data(Qt.UserRole) for r in range(t.rowCount())]  # noqa: E731
    assert col(2) == sorted(col(2), reverse=True) and t.item(0, 6).text().startswith("BEST")
    t.sortItems(1, Qt.AscendingOrder)
    assert col(1) == list(range(2, 14))
    t.sortItems(4, Qt.DescendingOrder)
    assert t.item(0, 4).text() == "18,000"
    w._select_data(w.cmb_autok_filter, "top10")
    assert len([r for r in range(t.rowCount()) if t.isRowHidden(r)]) == 2
    w._select_data(w.cmb_autok_filter, "all")
    t.sortItems(1, Qt.AscendingOrder)
    t.selectRow(7)
    w.rb_auto.setChecked(True)
    w.apply_selected_k()
    assert w.rb_fixed.isChecked() and w.spin_k.value() == 9


# ------------------------------------------------------------------ activity log
def test_log_starts_at_column_zero_and_auto_scroll_syncs(window, tmp_path):
    w = window
    w.log("info", "x" * 2000)
    for i in range(200):
        w.log("ok", f"line {i}")
    view = w.log_view.view
    assert view.horizontalScrollBar().value() == 0
    assert view.verticalScrollBar().value() == view.verticalScrollBar().maximum()
    assert view.textCursor().positionInBlock() == 0
    assert not view.document().isUndoRedoEnabled()
    w.act_auto_scroll.trigger()
    assert not w.log_view.auto_scroll and not w.settings.auto_scroll
    w.log_view.chk_autoscroll.setChecked(True)
    assert w.act_auto_scroll.isChecked()
    w.log("warn", "careful warning line")
    w.log_view.cmb_filter.setCurrentIndex(1)
    assert "careful warning line" in view.toPlainText() and "line 5" not in view.toPlainText()
    w.log_view.cmb_filter.setCurrentIndex(0)
    assert "[WARN ] careful warning line" in w.export_log(tmp_path / "log.txt").read_text(encoding="utf-8")


def test_show_log_toggle(window):
    window.act_show_log.trigger()
    assert window.log_view.isHidden() and not window.settings.show_log
    window.act_show_log.trigger()
    assert window.log_view.isVisible()


# ------------------------------------------------------------------ drag and drop
def _mime(path: Path) -> QMimeData:
    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile(str(path))])
    return m


def test_drag_and_drop_folder(window, tmp_path):
    folder = tmp_path / "Dropped Music"
    folder.mkdir()
    mime = _mime(folder)
    enter = QDragEnterEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    window.dragEnterEvent(enter)
    assert enter.isAccepted() and window.txt_input.property("dragActive") is True
    window.dropEvent(QDropEvent(QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert window.txt_input.text() == str(folder) and window.txt_input.property("dragActive") is False


# ------------------------------------------------------------------ pipelines, final states, pause
def test_all_in_one_success_leaves_green_full_progress(window, qtbot, settings, monkeypatch):
    w = window
    states = []
    monkeypatch.setattr(w.taskbar, "set_state", lambda hwnd, st: states.append(st))
    w.spin_k.setValue(3)
    w.run_all_in_one()
    qtbot.waitUntil(lambda: w.current_assignment is not None, timeout=TIMEOUT)
    wait_idle(qtbot, w)
    run_dir = Path(settings.output_dir) / "Clusters_K03"
    assert len([p for p in run_dir.rglob("*") if p.is_file()]) == 24
    assert w.progress.property("state") == "done" and w.progress.value() == w.progress.maximum()
    assert w.lbl_phase.text() == "Completed successfully" and w.lbl_state.text() == "Ready"
    assert "indeterminate" in states and "normal" in states and states[-1] == "none"
    assert w.windowTitle() == APP_TITLE
    w.tbl_clusters.selectRow(0)
    assert w.tbl_files.rowCount() == 8
    rows = list(csv.reader(w.export_cluster_csv(Path(settings.output_dir) / "c.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 25
    assert rows[0] == ["Cluster", "File Name", "Size (Bytes)", "Size", "Confidence (%)", "Closest Other Folder",
                       "Path"]
    assert all(0 <= float(r[4]) <= 100 and r[5].startswith("Cluster_") and r[5] != r[0] for r in rows[1:])


def test_cancel_during_analysis(window, qtbot, settings, monkeypatch, decoder):
    w = window

    def slow_decoder(fp, params):
        time.sleep(0.15)
        return decoder(fp, params)

    w.decoder = slow_decoder
    w.spin_workers.setValue(1)
    w.run_analyze_only()
    qtbot.waitUntil(lambda: w.current_progress[0] >= 3 and w.current_progress[1] == 24, timeout=TIMEOUT)
    w.cancel_task()
    wait_idle(qtbot, w)
    done, total, phase = w.current_progress
    assert 3 <= done < 24 and w.progress.value() == done and w.progress.maximum() == 24
    assert w.progress.property("state") == "cancelled"
    assert w.lbl_phase.text().startswith("Cancelled") and w.lbl_state.text() == "Ready"
    assert w.lbl_progress.text().startswith(f"{phase}: Stopped at {done} / 24 files")


def test_failure_turns_progress_red(window, qtbot):
    w = window

    def broken(ctx):
        raise RuntimeError("Boom: simulated failure.\nSecond line.")

    w.start_job(broken, lambda r: None, "db", "Testing...")
    wait_idle(qtbot, w)
    assert w.progress.property("state") == "error" and w.lbl_phase.text().startswith("Failed")
    assert dialogs("critical")[-1][1] == "Task Failed" and w.lbl_state.text() == "Ready"


def test_pause_resume_ui(window, qtbot, tmp_path):
    w = window
    rows = []
    w.start_job(_endless_job(tmp_path / "p.db", rows), lambda r: None, "analyze", "Working...")
    qtbot.waitUntil(lambda: len(rows) > 3, timeout=TIMEOUT)
    w.toggle_pause()
    assert w.btn_pause.text() == "Resume" and w.btn_pause.objectName() == "resumeButton"
    assert w.act_pause.text() == "&Resume" and w.tb_actions["pause"].text() == "Resume"
    assert w.progress.property("state") == "paused" and w.lbl_state.text() == "Paused"
    w.toggle_pause()
    assert w.btn_pause.text() == "Pause" and w.btn_pause.objectName() == "pauseButton"
    w.cancel_task()
    qtbot.waitUntil(lambda: not w.is_busy, timeout=TIMEOUT)


def test_auto_k_unattended_and_attended_cancel(window, qtbot, settings):
    w = window
    w.rb_auto.setChecked(True)
    w.spin_kmin.setValue(2)
    w.spin_kmax.setValue(6)
    asked = []
    w.chk_unattended.setChecked(False)
    w.confirm_autok_choice = lambda best: asked.append(best)
    w.run_all_in_one()
    qtbot.waitUntil(lambda: bool(asked) and not w.is_busy, timeout=TIMEOUT)
    wait_idle(qtbot, w)
    assert asked == [3] and not Path(settings.output_dir).exists() and w.tbl_autok.rowCount() == 5
    assert w.lbl_state.text() == "Ready" and w.progress.property("state") == "cancelled"
    w.chk_unattended.setChecked(True)
    w.confirm_autok_choice = lambda best: pytest.fail("Unattended mode must not ask")
    w.run_all_in_one()
    qtbot.waitUntil(lambda: (Path(settings.output_dir) / "Clusters_K03").is_dir() and not w.is_busy,
                    timeout=TIMEOUT)
    wait_idle(qtbot, w)


def test_dry_run_then_write(window, qtbot, settings):
    w = window
    w.spin_k.setValue(3)
    w.run_analyze_only()
    wait_idle(qtbot, w)
    w.run_preview()
    qtbot.waitUntil(lambda: w.preview_assignment is not None and not w.is_busy, timeout=TIMEOUT)
    assert not Path(settings.output_dir).exists() and w.btn_execute_output.isEnabled()
    w.ask_choice = lambda *a, **k: 0
    w.execute_preview_output()
    qtbot.waitUntil(lambda: w.preview_assignment is None and not w.is_busy, timeout=TIMEOUT)
    assert len([p for p in (Path(settings.output_dir) / "Clusters_K03").rglob("*") if p.is_file()]) == 24


def test_existing_output_folder_dialog(window, qtbot, settings):
    w = window
    (Path(settings.output_dir) / "Clusters_K03").mkdir(parents=True)
    w._select_data(w.cmb_output_collision, "skip")
    choices = []
    w.ask_choice = lambda title, msg, opts, *a, **k: choices.append(opts) or 0
    w.run_all_in_one()
    qtbot.waitUntil(lambda: (Path(settings.output_dir) / "Clusters_K03 (1)").is_dir() and not w.is_busy,
                    timeout=TIMEOUT)
    wait_idle(qtbot, w)
    assert choices[0] == ["Create Renamed Folder 'Clusters_K03 (1)'", "Clean and Overwrite",
                          "Merge (Skip Existing Files)"]


def test_move_mode_requires_confirmation(window, settings, music_dir):
    window._select_data(window.cmb_output_mode, "move")
    window.ask_choice = lambda *a, **k: -1
    window.run_all_in_one()
    assert not window.is_busy and len(list(music_dir.rglob("*.mp3"))) > 0


def test_settings_change_cancel_keeps_database_then_reset(window, qtbot, settings):
    w = window
    w.run_analyze_only()
    wait_idle(qtbot, w)
    db = settings.effective_cache_db_path
    w.spin_duration.setValue(30)
    seen = []
    w.confirm_db_reset = lambda diffs: seen.append(diffs) or False
    w.run_analyze_only()
    assert not w.is_busy and get_db_summary(db)[0] == 24 and seen[0] == [("sample_duration_sec", 180, 30)]
    w.confirm_db_reset = lambda diffs: True
    w.run_analyze_only()
    wait_idle(qtbot, w)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT DISTINCT sample_duration FROM embeddings").fetchall() == [(30,)]
    conn.close()


def test_changing_the_key_mode_converts_keys_without_reanalysis(window, qtbot, settings, fake_embedder):
    w = window
    w.run_analyze_only()
    wait_idle(qtbot, w)
    loads = fake_embedder.loads
    w._select_data(w.cmb_key_mode, "filename_with_extension")
    asked = []
    w.confirm_key_conversion = lambda old, new: asked.append((old, new)) or 0
    w.run_analyze_only()
    qtbot.waitUntil(lambda: bool(asked), timeout=TIMEOUT)
    wait_idle(qtbot, w)
    assert asked == [("alnum_and_ascii_dash_only", "filename_with_extension")]
    assert read_saved_key_mode(settings.effective_cache_config_path) == "filename_with_extension"
    keys = [r[0] for r in sqlite3.connect(settings.effective_cache_db_path).execute("SELECT file_name FROM embeddings")]
    assert len(keys) == 24 and all(k.endswith((".mp3", ".flac")) for k in keys)
    assert fake_embedder.loads == loads  # The retried analysis found nothing pending.


def test_problem_tracks_view_and_export(window, qtbot, music_dir, tmp_path):
    from conftest import write_track
    write_track(music_dir, "Dead Air.mp3", marker=b"SILENT")
    w = window
    w.run_analyze_only()
    wait_idle(qtbot, w)
    w.cmb_issue_filter.setCurrentText("Silent")
    assert w.tbl_issues.rowCount() == 1 and "Dead Air" in w.tbl_issues.item(0, 1).text()
    w.cmb_issue_filter.setCurrentText("All Problems")
    rows = list(csv.reader(w.export_issues(tmp_path / "p.csv").open(encoding="utf-8-sig")))
    assert rows[0] == ["Kind", "File", "Reason"]


def test_delete_reset_database(window, qtbot, settings):
    w = window
    w.run_analyze_only()
    wait_idle(qtbot, w)
    assert w.db_guard.is_held
    w.ask_choice = lambda *a, **k: 0
    w.delete_reset_db()
    assert not settings.effective_cache_db_path.exists() and not w.db_guard.is_held
    assert list((settings.effective_cache_db_path.parent / "backups").glob("*.db"))
    assert w.lbl_db.text().startswith("Database: 0 files")


def test_validation_messages_are_multi_line(window, qtbot, music_dir):
    window.txt_input.setText("/no/such/folder")
    window.run_all_in_one()
    title, text = dialogs("critical")[-1][1:]
    assert title == "Input Folder Not Found" and "\n" in text
    window.txt_input.setText(str(music_dir))
    window.spin_k.setValue(100)
    window.run_group_only()
    wait_idle(qtbot, window)
    text = dialogs("critical")[-1][2]
    assert ".\nRun 'Analyze Files' first." in text


# ------------------------------------------------------------------ tray and window state
def test_tray_icon_option_and_double_click_toggle(window, monkeypatch):
    w = window
    w.act_show_tray.setChecked(True)
    w._on_menu_show_tray(True)
    assert w.act_tray.isEnabled()
    w._on_menu_show_tray(False)
    w.act_show_tray.setChecked(False)
    w._apply_tray_visibility()
    assert not w.tray.isVisible() and not w.act_tray.isEnabled()
    calls = []
    monkeypatch.setattr(w, "showMaximized", lambda: calls.append("max"))
    monkeypatch.setattr(w, "showNormal", lambda: calls.append("normal"))
    monkeypatch.setattr(w, "isMaximized", lambda: True)
    w.toggle_window_from_tray()  # Visible -> hide to tray, remembering the maximized state.
    assert w.isHidden() and w._restore_maximized
    w._on_tray_activated(mw.QSystemTrayIcon.Trigger)  # Single click does nothing.
    assert calls == []
    w._on_tray_activated(mw.QSystemTrayIcon.DoubleClick)
    assert calls == ["max"]


def test_about_dialog_shows_author_link_and_version(window, qtbot):
    dlg = AboutDialog(window.app_icon, window)
    qtbot.addWidget(dlg)
    text = dlg.text_label.text()
    assert APP_AUTHOR in text and APP_URL in text and APP_VERSION in text and "-bit" in text
    assert dlg.text_label.openExternalLinks()


# ------------------------------------------------------------------ safe shutdown
def _endless_job(db_path, rows_written):
    def job(ctx):
        conn = open_cache_db(db_path)
        params = AudioParams("m", 180, 40, True)
        try:
            i = 0
            while ctx.control.checkpoint():
                i += 1
                upsert_embedding(conn, f"k{i}", params, b"x" * 64)
                rows_written.append(i)
                ctx.progress("Extracting acoustic fingerprints from audio files", i, 12986)
                time.sleep(0.005)
            return i
        finally:
            close_cache_db(conn)
    return job


def test_close_event_with_active_task_stops_saves_and_exits(window, qtbot, tmp_path):
    w = window
    db = tmp_path / "close_test.db"
    rows, texts, results = [], [], []
    w.start_job(_endless_job(db, rows), results.append, "analyze")
    qtbot.waitUntil(lambda: len(rows) > 20 and w.current_progress[0] > 0, timeout=TIMEOUT)
    w.confirm_stop_and_exit = lambda text: texts.append(text) or True
    assert w.close() is False and w.isVisible() and w._shutting_down
    assert w.lbl_state.text() == "Shutting down safely, saving progress..."
    assert "/ 12,986" in texts[0]
    qtbot.waitUntil(lambda: w._force_quit, timeout=TIMEOUT)
    assert results[0] == get_db_summary(db)[0] == len(rows)
    wal = Path(f"{db}-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    assert w.quits and not w.isVisible()


def test_sigint_uses_same_safe_shutdown_without_asking(window, qtbot, tmp_path):
    w = window
    rows, results = [], []
    w.start_job(_endless_job(tmp_path / "s.db", rows), results.append, "analyze")
    qtbot.waitUntil(lambda: len(rows) > 5, timeout=TIMEOUT)
    w.confirm_stop_and_exit = lambda text: pytest.fail("SIGINT must not ask")
    w.request_signal_close()
    qtbot.waitUntil(lambda: w._force_quit, timeout=TIMEOUT)
    assert results[0] == get_db_summary(tmp_path / "s.db")[0]


def test_idle_close_confirmation(window):
    window.chk_confirm_exit.setChecked(True)
    window.collect_settings()
    window.ask_yes_no = lambda *a, **k: False
    assert window.close() is False and window.isVisible()
    window.ask_yes_no = lambda *a, **k: True
    assert window.close() is True


# ------------------------------------------------------------------ round 3: visual details and behaviour
def _icon_colors(icon, mode):
    img = icon.pixmap(24, 24, mode).toImage()
    colors = [img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height())]
    return [c for c in colors if c.alpha() > 200]


def test_colored_buttons_have_white_icons_that_stay_visible_when_disabled(window):
    from PySide6.QtGui import QIcon
    for btn in (window.btn_all, window.btn_pause, window.btn_cancel):
        opaque = _icon_colors(btn.icon(), QIcon.Normal)
        assert opaque and all(c.lightness() > 240 for c in opaque), btn.text()  # White on the colored button.
        disabled = _icon_colors(btn.icon(), QIcon.Disabled)
        assert disabled and all(c.lightness() < 200 for c in disabled), btn.text()  # Muted but drawn.
    window._update_pause_ui(True)
    assert window.btn_pause.objectName() == "resumeButton"
    assert all(c.lightness() > 240 for c in _icon_colors(window.btn_pause.icon(), QIcon.Normal))
    window._update_pause_ui(False)


def test_all_in_one_keeps_its_original_disabled_look():
    from audio_similarity_grouper.gui.themes import build_qss
    for c in (DARK, LIGHT):
        qss = build_qss(c)
        assert (f"QPushButton#primaryButton:disabled {{ background: {c['button_pressed']}; color: {c['disabled']}; "
                f"border: 1px solid {c['accent']}; }}") in qss
        assert f"QPushButton#primaryButton {{ background: {c['accent']};" in qss


def test_checkable_menu_options_show_their_state_in_their_icon(window):
    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&View")
    checkable = [a for a in menu.actions() if a.isCheckable()]
    assert {a.text() for a in checkable} == {"Show Activity &Log", "&Auto-Scroll Activity Log",
                                             "Show System Tra&y Icon", "&Minimize to System Tray"}
    for act in [a for a in menu.actions() if not a.isSeparator()]:
        assert not act.icon().isNull(), f"{act.text()} has no icon (its text would be misaligned)"
    for act in checkable:
        act.setChecked(True)
        on = act.icon().cacheKey()
        act.setChecked(False)
        off = act.icon().cacheKey()
        act.setChecked(True)
        assert on != off and act.icon().cacheKey() == on, act.text()


def test_extensions_are_alphabetical_left_to_right_and_ffmpeg_ones_dimmed(window):
    from audio_similarity_grouper.gui.pages import EXTENSION_COLUMNS
    from audio_similarity_grouper.settings import FFMPEG_EXTENSIONS
    grid = window.chk_ext[".mp3"].parentWidget().layout().itemAt(0).layout()
    ordered = []
    for i in range(grid.count()):
        row, col, _, _ = grid.getItemPosition(i)
        ordered.append((row, col, grid.itemAt(i).widget().text()))
    texts = [t for _, _, t in sorted(ordered)]
    assert texts == sorted(texts) and texts[:3] == [".aac", ".ac3", ".aif"]
    assert all(row == i // EXTENSION_COLUMNS for i, (row, col, _) in enumerate(sorted(ordered)))
    for ext, cb in window.chk_ext.items():
        assert cb.text() == ext and cb.property("needsFfmpeg") == (ext in FFMPEG_EXTENSIONS)
    assert QApplication.instance().styleSheet().count('QCheckBox[needsFfmpeg="true"]') == 1


def test_panel_order_and_titles(window):
    def titles(tab_index):
        page = window.tabs.widget(tab_index)
        boxes = page.findChildren(QGroupBox)
        return [b.title() for b in sorted(boxes, key=lambda b: b.mapTo(page, b.rect().topLeft()).y())]
    assert titles(2) == ["Output Folders", "FFmpeg", "File Types and Filters", "Database", "Database Backups",
                         "General"]
    assert titles(3) == ["Audio Analysis and Model", "Grouping Parameters", "Performance"]
    assert window.menu_recent.title() == "&Recent Input Folders"
    labels = [lbl.text() for lbl in window.findChildren(QLabel)]
    assert "Back Up Every:" in labels and "Or After Analyzing:" in labels and "File Identification Key:" in labels
    assert not [t for t in labels if re.search(r"\bsongs?\b|\btracks?\b", t, re.IGNORECASE)]


def test_autok_cells_keep_their_tooltips(window, qtbot):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip
    w = window
    w.tabs.setCurrentIndex(1)
    w._populate_autok(_fake_outcome())
    t, vp = w.tbl_autok, w.tbl_autok.viewport()
    assert not t.toolTip() and t.horizontalHeader().toolTip()
    for col in range(t.columnCount()):
        assert t.item(0, col).toolTip(), col
        pos = t.visualRect(t.model().index(1, col)).center()
        for dx in range(3):  # A user hovering: several tooltip events while the mouse moves slightly.
            p = pos + QPoint(dx, 0)
            QApplication.sendEvent(vp, QHelpEvent(QEvent.ToolTip, p, vp.mapToGlobal(p)))
            qtbot.wait(5)
            assert QToolTip.isVisible() and QToolTip.text() == t.item(1, col).toolTip(), (col, dx)
    QToolTip.hideText()


def test_list_tooltips_do_not_flicker_over_items_without_their_own(window, qtbot):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip
    w = window
    w.tabs.setCurrentIndex(2)
    w.txt_custom_ext.setText(".dsf")
    w.add_custom_extension()
    qtbot.wait(20)
    lst, vp = w.lst_custom_ext, w.lst_custom_ext.viewport()
    pos = lst.visualItemRect(lst.item(0)).center()
    for dx in range(3):
        p = pos + QPoint(dx, 0)
        QApplication.sendEvent(vp, QHelpEvent(QEvent.ToolTip, p, vp.mapToGlobal(p)))
        qtbot.wait(5)
        assert QToolTip.isVisible() and QToolTip.text() == lst.toolTip()
    QToolTip.hideText()


def test_cancel_saves_the_analyzed_files_even_below_the_commit_batch(window, qtbot, settings, decoder):
    w = window
    w.spin_commit.setValue(100)
    w.spin_workers.setValue(1)

    def slow_decoder(fp, params):
        time.sleep(0.12)
        return decoder(fp, params)

    w.decoder = slow_decoder
    w.run_analyze_only()
    qtbot.waitUntil(lambda: w.current_progress[0] >= 5 and w.current_progress[1] == 24, timeout=TIMEOUT)
    w.cancel_task()
    wait_idle(qtbot, w)
    saved = get_db_summary(settings.effective_cache_db_path)[0]
    assert 5 <= saved < 24
    log = w.log_view.view.toPlainText()
    assert f"[DATABASE] Progress saved: {saved} new fingerprint(s)" in log
    assert w.lbl_db.text().startswith(f"Database: {saved} files")


def test_activity_log_is_always_single_line(window):
    w = window
    w.log("info", "[BACKUP] Automatic backup created:\n    C:\\backups\\x.db")
    w.show_error("Input Folder Required", "Select a folder with audio files first.")
    entries = [e[2] for e in w.log_view.entries[-2:]]
    assert entries == ["[BACKUP] Automatic backup created: C:\\backups\\x.db",
                       "[ERROR] Input Folder Required: Select a folder with audio files first."]


def test_dependency_check_separates_the_onnx_section(window, monkeypatch):
    shown = []
    monkeypatch.setattr(window, "_show_text_box", lambda title, header, text: shown.append(text))
    window.check_dependencies()
    lines = shown[0].split("\n")
    onnx = next(i for i, line in enumerate(lines) if line.startswith("ONNX model:"))
    assert lines[onnx - 1] == ""


def test_relative_input_folder_typed_in_the_window(window, qtbot, settings, music_dir):
    import os
    from audio_similarity_grouper.settings import app_base_dir
    try:
        relative = os.path.relpath(music_dir, app_base_dir())
    except ValueError:
        pytest.skip("Different drives")
    window.txt_input.setText(relative)
    window.run_analyze_only()
    wait_idle(qtbot, window)
    assert get_db_summary(settings.effective_cache_db_path)[0] == 24
    assert window.txt_input.text() == relative  # What the user typed is kept.
    assert str(music_dir) in window.log_view.view.toPlainText()


def test_tensorflow_engine_cannot_be_chosen_when_it_is_not_included(window, monkeypatch, qtbot, tmp_path,
                                                                     fake_embedder, decoder):
    from audio_similarity_grouper.gui import pages
    monkeypatch.setattr(pages, "tensorflow_available", lambda: False)
    monkeypatch.setattr(mw, "tensorflow_available", lambda: False)
    s = load_settings(tmp_path / "none.json")
    s.inference_engine = "tensorflow"
    w = mw.MainWindow(s, tmp_path / "tf.json", embedder_factory=fake_embedder, decoder=decoder)
    qtbot.addWidget(w)
    tf_index = w.cmb_inference.findData("tensorflow")
    assert not w.cmb_inference.model().item(tf_index).isEnabled()
    assert w.cmb_inference.itemText(tf_index).endswith("(not included in this version)")
    assert w.cmb_inference.currentData() == "auto"
    w._force_quit = True
    w.close()


def test_database_from_a_newer_version_is_refused_with_a_message(window, qtbot, settings):
    import sqlite3
    from audio_similarity_grouper import cache_db
    db = settings.effective_cache_db_path
    cache_db.close_cache_db(cache_db.open_cache_db(db))
    window.db_guard.release()
    conn = sqlite3.connect(db)
    conn.execute(f"PRAGMA user_version = {cache_db.SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    window.db_guard.acquire(db)
    assert window.ensure_cache_consistency(window.collect_settings()) is False
    errors = [d for d in dialogs() if "Database Error" in d[1]]
    assert errors and "newer version" in errors[-1][2]


def test_cluster_prefix_cannot_receive_characters_not_allowed_in_folder_names(window, qtbot):
    edit = window.txt_prefix
    edit.clear()
    edit.setFocus()
    qtbot.keyClicks(edit, 'My*Clu:ster?<1>|"/\\_')
    assert edit.text() == "MyCluster1_"
    edit.selectAll()
    edit.insert("Pasted: A/B?")  # Same path as pasting from the clipboard.
    assert edit.text() == "Pasted AB"
    assert window.collect_settings().cluster_prefix == "Pasted AB"


def test_cluster_explorer_lists_the_least_certain_files_first(window, qtbot, settings, monkeypatch):
    w = window
    w.spin_k.setValue(3)
    w.run_analyze_only()
    wait_idle(qtbot, w)
    w.run_preview()
    qtbot.waitUntil(lambda: w.preview_assignment is not None and not w.is_busy, timeout=TIMEOUT)
    t = w.tbl_files
    assert [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())] == \
        ["File", "Size", "Confidence", "Closest Other Folder"]
    folder = w.tbl_clusters.item(w.tbl_clusters.currentRow(), 0).text()
    assert t.rowCount() == 8
    values = [t.item(r, 2).data(Qt.UserRole) for r in range(t.rowCount())]
    assert values == sorted(values) and all(0.0 <= v <= 1.0 for v in values)
    assert all(t.item(r, 2).text().endswith(" %") for r in range(t.rowCount()))
    assert all(t.item(r, 3).text().startswith("Cluster_") and t.item(r, 3).text() != folder
               for r in range(t.rowCount()))
    # Each row still shows the fit of its own file after sorting.
    a = w.preview_assignment
    by_path = {display_path(fp): a.fit_at(folder, i) for i, fp in enumerate(a.clusters[folder])}
    for r in range(t.rowCount()):
        fit = by_path[t.item(r, 0).data(Qt.UserRole)]
        assert t.item(r, 2).data(Qt.UserRole) == pytest.approx(fit.confidence) and t.item(r, 3).text() == fit.runner_up
    # Search keeps working on the file names.
    first = t.item(0, 0).text()
    w.txt_file_search.setText(first)
    assert [r for r in range(t.rowCount()) if not t.isRowHidden(r)] == [0]
    w.txt_file_search.clear()
    # Double-click plays the file.
    opened = []
    monkeypatch.setattr(mw.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    t.cellDoubleClicked.emit(0, 2)
    assert Path(opened[0]) == Path(t.item(0, 0).data(Qt.UserRole))
    # Writing the previewed assignment keeps the confidence values, now for the written files.
    w.ask_choice = lambda *a, **k: 0
    w.execute_preview_output()
    qtbot.waitUntil(lambda: w.preview_assignment is None and not w.is_busy, timeout=TIMEOUT)
    written = w.current_assignment
    assert written.fits == a.fits
    assert all(Path(display_path(fp)).parent.parent.name == "Clusters_K03" for _, fp in written.iter_items())
    w.tbl_clusters.selectRow(0)
    assert t.item(0, 2).text() != "—"
