"""Main application window for Audio Similarity Grouper (behaviour; widgets are built in pages.py)."""

from __future__ import annotations

import copy
import csv
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import shiboken6
from PySide6.QtCore import QByteArray, QEvent, QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices, QIcon
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QLineEdit,
                               QMainWindow, QMessageBox, QPushButton, QRadioButton, QSpinBox,
                               QSystemTrayIcon)

from .. import APP_NAME, APP_TITLE, cache_db
from ..audio import find_onnx_model, module_available, read_onnx_metadata
from ..cache_db import AudioParams
from ..clustering import estimate_silhouette_memory
from ..formatting import format_byte_size, format_eta, format_int, format_percent, sentence_lines
from ..naming import KEY_MODE_LABELS, KEY_MODES
from ..output import ClusterAssignment, resolve_output_run_dir, run_folder_base_name
from ..paths import display_path
from ..platform_utils import (TaskbarProgress, configure_ffmpeg, detect_ffmpeg, ffmpeg_version,
                              package_version, play_notification_sound, process_memory, set_dark_title_bar, set_prevent_sleep,
                              shutdown_pc, sleep_pc)
from ..settings import (OUTPUT_MODE_LABELS, AppSettings, normalize_extension,
                        parse_excluded_folders, save_settings)
from ..tasks import PHASE_UNITS, Issue, TaskRequest, TaskResult
from .icons import ICONS
from .pages import (AUTOK_COLUMN_TIPS, ENGINE_HELP, NORMALIZATION_HELP, UiBuilderMixin, icon_for,
                    tensorflow_available)
from .themes import apply_theme
from .widgets import (AboutDialog, CountdownDialog, ItemViewTooltipFilter, NumericTableItem, dropped_folder,
                      format_tooltip, text_item)
from .worker import TaskWorker, start_worker

KIND_STATUS = {"analyze": "Extracting acoustic fingerprints...", "autok": "Evaluating folder counts (Auto-K)...",
               "group": "Grouping files...", "stats": "Reading database statistics...",
               "prune_scan": "Looking for missing files...", "rekey": "Converting database keys...",
               "db": "Working on the database..."}


class _BackupNotifier(QObject):
    finished = Signal(str, str)  # backup path, error message


class MainWindow(UiBuilderMixin, QMainWindow):
    """Top-level window: menus, toolbar, tabs, activity log, status bar, tray and taskbar progress."""

    def __init__(self, settings: AppSettings, settings_path: Path | None = None,
                 embedder_factory=None, decoder=None, app_icon: QIcon | None = None):
        super().__init__()
        self.settings = settings
        self.settings_path = settings_path
        self.embedder_factory = embedder_factory
        self.decoder = decoder
        self.app_icon = app_icon if app_icon is not None and not app_icon.isNull() else ICONS.get("analyze")
        self.is_dark = False

        # Task state
        self.worker: TaskWorker | None = None
        self.thread = None
        self.current_kind: str | None = None
        self.current_progress = (0, 0, "")
        self._finish_cb = None
        self._next_step = None
        self._run_success = False
        self._pipeline_active = False
        self._final_state = "running"
        self._phase_name = ""
        self._phase_start = time.monotonic()
        self._shutting_down = False
        self._exit_after_task = False
        self._force_quit = False
        self._signal_close = False
        self._restore_maximized = False
        self._min_width_applied = False
        self._backup_thread: threading.Thread | None = None
        self._last_backup_time: datetime | None = None
        self._db_rows = 0

        # Results state
        self.last_scan = None
        self.current_assignment: ClusterAssignment | None = None
        self.preview_assignment: ClusterAssignment | None = None
        self.last_run_dir: Path | None = None
        self.last_ranked = []
        self.issues: list[Issue] = []

        self.db_guard = cache_db.DatabaseGuard()
        self.taskbar = TaskbarProgress()
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(self.app_icon)
        self.setAcceptDrops(True)
        self.resize(1260, 900)

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_central()
        self._build_statusbar()
        self._build_tray()
        self._wrap_all_tooltips()
        self._item_view_tips = ItemViewTooltipFilter(self)
        for view in self.findChildren(QAbstractItemView):
            view.viewport().installEventFilter(self._item_view_tips)

        self._backup_notifier = _BackupNotifier(self)
        self._backup_notifier.finished.connect(self._on_idle_backup_finished)

        self._apply_settings_to_ui()
        self._connect_autosave()
        self.winId()  # Create the native window now, like .NET's OnHandleCreated, so DWM theming applies at once.
        self.apply_theme(self.settings.theme)
        self._restore_layout()
        self._detect_last_backup()
        self._apply_tray_visibility()

        self._status_timer = QTimer(self, interval=10_000)
        self._status_timer.timeout.connect(self.refresh_status_bar)
        self._status_timer.start()
        self._memory_timer = QTimer(self, interval=2_000)
        self._memory_timer.timeout.connect(self._refresh_memory_label)
        self._memory_timer.start()
        self._idle_backup_timer = QTimer(self, interval=60_000)
        self._idle_backup_timer.timeout.connect(self._maybe_idle_backup)
        self._idle_backup_timer.start()
        self._save_timer = QTimer(self, singleShot=True, interval=800)
        self._save_timer.timeout.connect(self.save_settings_now)

        self.db_guard.acquire(self.settings.effective_cache_db_path)
        self.set_state("Ready")
        self._set_busy(False)
        self.refresh_status_bar()
        self._refresh_memory_label()
        self.log("info", f"{APP_TITLE} ready.\nSettings file: {self.settings_path or '(default)'}")

    # ==================================================================
    # SETTINGS <-> UI
    # ==================================================================
    @staticmethod
    def _select_data(combo: QComboBox, value) -> None:
        combo.setCurrentIndex(max(0, combo.findData(value)))

    def _apply_settings_to_ui(self) -> None:
        s = self.settings
        self.txt_input.setText(s.input_dir)
        self.txt_output.setText(s.output_dir)
        self.chk_recursive.setChecked(s.recursive_scan)
        (self.rb_auto if s.cluster_mode == "auto" else self.rb_fixed).setChecked(True)
        self.spin_k.setValue(s.fixed_k)
        self.spin_kmin.setValue(s.autok_min)
        self.spin_kmax.setValue(s.autok_max)
        self.spin_kstep.setValue(s.autok_step)
        self.chk_unattended.setChecked(s.auto_unattended)
        self._select_data(self.cmb_output_mode, s.output_mode)
        self._select_data(self.cmb_when_finished, s.when_finished)
        enabled = {e.lower() for e in s.enabled_extensions}
        for ext, cb in self.chk_ext.items():
            cb.setChecked(ext in enabled)
        self.lst_custom_ext.clear()
        self.lst_custom_ext.addItems(sorted(set(s.custom_extensions)))
        self.txt_excluded.setText(s.excluded_folders)
        self.txt_ffmpeg.setText(s.ffmpeg_path)
        self.txt_prefix.setText(s.cluster_prefix)
        self._select_data(self.cmb_output_collision, s.output_collision_policy)
        self.txt_db_path.setText(s.cache_db_path)
        self.txt_db_path.setPlaceholderText(str(s.effective_cache_db_path))
        self._select_data(self.cmb_key_mode, s.cache_key_mode)
        self._select_data(self.cmb_db_collision, s.db_collision_policy)
        self.spin_commit.setValue(s.commit_batch_size)
        self.chk_backup_enabled.setChecked(s.backup_enabled)
        self.spin_backup_minutes.setValue(s.backup_interval_minutes)
        self.spin_backup_tracks.setValue(s.backup_every_tracks)
        self.chk_backup_destructive.setChecked(s.backup_before_destructive)
        self.txt_backup_folder.setText(s.backup_folder)
        self.spin_backup_keep.setValue(s.backup_max_keep)
        self.chk_prevent_sleep.setChecked(s.prevent_sleep)
        self.chk_confirm_exit.setChecked(s.confirm_exit_idle)
        self._select_data(self.cmb_normalization, s.normalization)
        (self.rb_full if s.autok_engine == "full" else self.rb_minibatch).setChecked(True)
        self.spin_batch.setValue(s.autok_batch_size)
        self.spin_ninit.setValue(s.autok_n_init)
        self.spin_sample.setValue(s.autok_sample_size)
        self.txt_model_id.setText(s.model_id)
        engine = s.inference_engine if s.inference_engine != "tensorflow" or tensorflow_available() else "auto"
        self._select_data(self.cmb_inference, engine)
        self.spin_duration.setValue(s.sample_duration_sec)
        self.spin_trim.setValue(s.trim_silence_top_db)
        self.chk_rms.setChecked(s.enable_rms_normalization)
        self.spin_workers.setValue(s.decode_workers)
        self.chk_reserve_memory.setChecked(s.reserve_inference_memory)
        self.log_view.set_auto_scroll(s.auto_scroll)
        self.act_auto_scroll.setChecked(s.auto_scroll)
        self.act_show_log.setChecked(s.show_log)
        self.log_view.setVisible(s.show_log)
        self.act_show_tray.setChecked(s.show_tray_icon)
        self.act_tray.setChecked(s.minimize_to_tray)
        self._select_data(self.cmb_autok_filter, s.autok_table_filter)
        self._update_k_mode_enabled()
        self._update_engine_enabled()
        self._update_normalization_help()
        self._update_autok_preview()
        self._update_sample_memory()

    def collect_settings(self) -> AppSettings:
        """Copies the current UI state into self.settings and returns it."""
        s = self.settings
        s.input_dir = self.txt_input.text().strip()
        s.output_dir = self.txt_output.text().strip()
        s.recursive_scan = self.chk_recursive.isChecked()
        s.cluster_mode = "auto" if self.rb_auto.isChecked() else "fixed"
        s.fixed_k = self.spin_k.value()
        s.autok_min = self.spin_kmin.value()
        s.autok_max = self.spin_kmax.value()
        s.autok_step = self.spin_kstep.value()
        s.auto_unattended = self.chk_unattended.isChecked()
        s.output_mode = self.cmb_output_mode.currentData()
        s.when_finished = self.cmb_when_finished.currentData()
        s.enabled_extensions = [ext for ext, cb in self.chk_ext.items() if cb.isChecked()]
        s.custom_extensions = [self.lst_custom_ext.item(i).text() for i in range(self.lst_custom_ext.count())]
        s.excluded_folders = self.txt_excluded.text().strip()
        s.ffmpeg_path = self.txt_ffmpeg.text().strip()
        s.cluster_prefix = self.txt_prefix.text()
        s.output_collision_policy = self.cmb_output_collision.currentData()
        s.cache_db_path = self.txt_db_path.text().strip()
        s.cache_key_mode = self.cmb_key_mode.currentData()
        s.db_collision_policy = self.cmb_db_collision.currentData()
        s.commit_batch_size = self.spin_commit.value()
        s.backup_enabled = self.chk_backup_enabled.isChecked()
        s.backup_interval_minutes = self.spin_backup_minutes.value()
        s.backup_every_tracks = self.spin_backup_tracks.value()
        s.backup_before_destructive = self.chk_backup_destructive.isChecked()
        s.backup_folder = self.txt_backup_folder.text().strip()
        s.backup_max_keep = self.spin_backup_keep.value()
        s.prevent_sleep = self.chk_prevent_sleep.isChecked()
        s.confirm_exit_idle = self.chk_confirm_exit.isChecked()
        s.normalization = self.cmb_normalization.currentData()
        s.autok_engine = "full" if self.rb_full.isChecked() else "minibatch"
        s.autok_batch_size = self.spin_batch.value()
        s.autok_n_init = self.spin_ninit.value()
        s.autok_sample_size = self.spin_sample.value()
        s.model_id = self.txt_model_id.text().strip()
        s.inference_engine = self.cmb_inference.currentData()
        s.sample_duration_sec = self.spin_duration.value()
        s.trim_silence_top_db = self.spin_trim.value()
        s.enable_rms_normalization = self.chk_rms.isChecked()
        s.decode_workers = self.spin_workers.value()
        s.reserve_inference_memory = self.chk_reserve_memory.isChecked()
        s.auto_scroll = self.log_view.auto_scroll
        s.show_log = self.act_show_log.isChecked()
        s.show_tray_icon = self.act_show_tray.isChecked()
        s.minimize_to_tray = self.act_tray.isChecked()
        s.autok_table_filter = self.cmb_autok_filter.currentData()
        return s

    def _connect_autosave(self) -> None:
        for w in self.findChildren(QLineEdit):
            w.textChanged.connect(self._schedule_save)
        for w in self.findChildren(QSpinBox):
            w.valueChanged.connect(self._schedule_save)
        for w in self.findChildren(QCheckBox) + self.findChildren(QRadioButton):
            w.toggled.connect(self._schedule_save)
        for w in self.findChildren(QComboBox):
            w.currentIndexChanged.connect(self._schedule_save)

    def _schedule_save(self, *_args) -> None:
        if hasattr(self, "_save_timer"):
            self._save_timer.start()

    def _wrap_all_tooltips(self) -> None:
        """Long tooltips get one sentence per line (breaks only after a period, never inside a sentence)."""
        for w in self.findChildren(QObject):
            if hasattr(w, "toolTip") and hasattr(w, "setToolTip"):
                tip = w.toolTip()
                if tip:
                    w.setToolTip(format_tooltip(tip))

    def _capture_layout(self) -> None:
        s = self.settings
        s.window_geometry = bytes(self.saveGeometry().toBase64()).decode("ascii")
        s.window_state = bytes(self.saveState().toBase64()).decode("ascii")
        if self.log_view.isVisible():
            s.splitter_state = bytes(self.splitter.saveState().toBase64()).decode("ascii")
        s.results_splitter_state = bytes(self.results_splitter.saveState().toBase64()).decode("ascii")

    def _restore_layout(self) -> None:
        s = self.settings
        try:
            if s.window_geometry:
                self.restoreGeometry(QByteArray.fromBase64(s.window_geometry.encode("ascii")))
            if s.window_state:
                self.restoreState(QByteArray.fromBase64(s.window_state.encode("ascii")))
            if s.splitter_state:
                self.splitter.restoreState(QByteArray.fromBase64(s.splitter_state.encode("ascii")))
            else:
                self.splitter.setSizes([620, 240])
            if s.results_splitter_state:
                self.results_splitter.restoreState(QByteArray.fromBase64(s.results_splitter_state.encode("ascii")))
        except (ValueError, UnicodeError):
            self.reset_layout()

    def save_settings_now(self) -> None:
        self.collect_settings()
        self._capture_layout()
        try:
            save_settings(self.settings, self.settings_path)
        except OSError as ex:
            self.log("error", f"[SETTINGS] The settings could not be saved: {ex}")
        self.refresh_status_bar()

    # ==================================================================
    # THEME, ICONS, STATUS AND LOG
    # ==================================================================
    def apply_theme(self, theme: str) -> None:
        self.is_dark = apply_theme(QApplication.instance(), theme)
        self.settings.theme = theme
        if theme in self.act_theme:
            self.act_theme[theme].setChecked(True)
        self._refresh_icons()
        self.log_view.set_dark(self.is_dark)
        set_dark_title_bar(int(self.winId()), self.is_dark)
        self.refresh_status_bar()

    def set_theme(self, theme: str) -> None:
        self.apply_theme(theme)
        self._schedule_save()

    def _refresh_icons(self) -> None:
        """Re-draws every icon in the current theme color."""
        for obj in self.findChildren(QAction) + self.findChildren(QPushButton):
            name = obj.property("iconName")
            if name:
                obj.setIcon(icon_for(obj, name))
        for name, menu in (("recent", self.menu_recent), ("theme", self.menu_theme)):
            menu.setIcon(ICONS.get(name))
        self._update_pause_ui(bool(self.worker and self.worker.control.is_paused))
        for act, name in ((self.tray_act_toggle, "layout"), (self.tray_act_cancel, "cancel")):
            act.setIcon(ICONS.get(name))

    def log(self, level: str, message: str) -> None:
        self.log_view.append(level, message)

    def set_state(self, text: str) -> None:
        self.lbl_state.setText(text)
        self._schedule_status_fit()

    # Status bar priorities: the state, database, memory and FFmpeg indicators always keep their figures
    # readable; when the window is too narrow, the analysis summary and then the last-backup indicator are
    # hidden (measured, not computed: font sizes and DPI scaling differ between computers).
    def _schedule_status_fit(self) -> None:
        if not getattr(self, "_status_fit_pending", False):
            self._status_fit_pending = True
            QTimer.singleShot(0, self._fit_status_bar)

    def _fit_status_bar(self) -> None:
        self._status_fit_pending = False
        if not shiboken6.isValid(self) or not self.statusBar().isVisible():
            return
        essential = (self.lbl_state, self.lbl_db, self.lbl_memory, self.lbl_ffmpeg)
        optional = (self.lbl_audio, self.lbl_backup)  # Hidden in this order, shown again in reverse order.
        hidden_at = self.__dict__.setdefault("_status_hidden_at", {})
        width = self.statusBar().width()
        visible = [lbl for lbl in essential + optional if lbl.isVisibleTo(self)]
        squeezed = any(lbl.width() < lbl.minimumSizeHint().width() - 1 for lbl in visible)
        if squeezed:
            for lbl in optional:
                if lbl.isVisibleTo(self):
                    lbl.hide()
                    hidden_at[lbl] = width
                    self._schedule_status_fit()
                    return
            return
        for lbl in reversed(optional):  # Strict priority: a label never comes back before a more important one.
            if lbl in hidden_at:
                if width > hidden_at[lbl]:
                    del hidden_at[lbl]
                    lbl.show()
                    self._schedule_status_fit()  # Checked again: hidden once more if it does not fit.
                return

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_status_fit()

    def refresh_status_bar(self) -> None:
        s = self.settings
        db_path = AppSettings(cache_db_path=self.txt_db_path.text()).effective_cache_db_path  # Relative too.
        rows, size = cache_db.get_db_summary(db_path)
        self._db_rows = rows
        self.lbl_db.setText(f"Database: {format_int(rows)} files | {format_byte_size(size)}")
        if not self.chk_backup_enabled.isChecked():
            self.lbl_backup.setText("Automatic Backups: Off")
        elif self._last_backup_time is None:
            self.lbl_backup.setText("Last Backup: Never")
        else:
            fmt = "%H:%M" if self._last_backup_time.date() == datetime.now().date() else "%Y-%m-%d %H:%M"
            self.lbl_backup.setText(f"Last Backup: {self._last_backup_time.strftime(fmt)}")
        params = AudioParams(self.txt_model_id.text().strip() or s.model_id, self.spin_duration.value(),
                             self.spin_trim.value(), self.chk_rms.isChecked())
        scaling = "L2" if self.cmb_normalization.currentData() == "l2" else "Z-Score"
        summary = f"{params.short_label()} | Feature normalization: {scaling}"
        self.lbl_audio.setText(summary)
        self.lbl_audio.setToolTip(format_tooltip(summary.replace(" | ", "\n") + "\n\n" + self.AUDIO_SUMMARY_TIP))
        self._schedule_status_fit()
        ffmpeg = detect_ffmpeg(self.collect_settings().resolved().ffmpeg_path)
        if ffmpeg:
            self.lbl_ffmpeg.setText("FFmpeg: OK")
            self.lbl_ffmpeg.setStyleSheet("color: #2EA043; font-weight: bold;")
            self.lbl_ffmpeg.setToolTip(f"FFmpeg found:\n{ffmpeg}")
        else:
            self.lbl_ffmpeg.setText("FFmpeg: Not Found")
            self.lbl_ffmpeg.setStyleSheet("color: #E5534B; font-weight: bold;")
            self.lbl_ffmpeg.setToolTip("FFmpeg was not found.\nSet its path in 'Settings' or add it to the PATH.\n"
                                       "Without it, M4A, AAC, WMA, APE and similar formats cannot be decoded.")
        self._update_sample_memory()

    def _refresh_memory_label(self) -> None:
        private, ws = process_memory()
        if private or ws:
            self.lbl_memory.setText(f"Memory Usage: {format_byte_size(private)} private | {format_byte_size(ws)} working set")

    def _detect_last_backup(self) -> None:
        backups = cache_db.list_backups(self.settings.effective_backup_folder)
        self._last_backup_time = datetime.fromtimestamp(backups[-1].stat().st_mtime) if backups else None

    def _on_backup_created(self, path: str) -> None:
        self._last_backup_time = datetime.now()
        self.refresh_status_bar()

    def _on_log_autoscroll(self, checked: bool) -> None:
        self.act_auto_scroll.setChecked(checked)
        self.settings.auto_scroll = checked
        self._schedule_save()

    def _on_menu_autoscroll(self, checked: bool) -> None:
        self.log_view.set_auto_scroll(checked)

    def _on_menu_show_log(self, checked: bool) -> None:
        if not checked:
            self.settings.splitter_state = bytes(self.splitter.saveState().toBase64()).decode("ascii")
        self.log_view.setVisible(checked)
        if checked and self.settings.splitter_state:
            self.splitter.restoreState(QByteArray.fromBase64(self.settings.splitter_state.encode("ascii")))
        self.settings.show_log = checked
        self._schedule_save()

    def _on_menu_show_tray(self, checked: bool) -> None:
        self.settings.show_tray_icon = checked
        self._apply_tray_visibility()
        self._schedule_save()

    def _on_menu_tray(self, checked: bool) -> None:
        self.settings.minimize_to_tray = checked
        self._schedule_save()

    def _apply_tray_visibility(self) -> None:
        show = self.act_show_tray.isChecked() and QSystemTrayIcon.isSystemTrayAvailable()
        self.tray.setVisible(show)
        self.act_tray.setEnabled(self.act_show_tray.isChecked())
        self.tray.setToolTip(APP_TITLE)
        if not self.act_show_tray.isChecked() and self.isHidden() and not self._force_quit:
            self.restore_from_tray()

    def reset_layout(self) -> None:
        self.showNormal()
        self.resize(1260, 900)
        self.splitter.setSizes([620, 240])
        self.results_splitter.setSizes([380, 700])
        self._schedule_save()

    def _update_k_mode_enabled(self, *_args) -> None:
        fixed = self.rb_fixed.isChecked()
        busy = self.is_busy
        self.spin_k.setEnabled(fixed and not busy)
        for w in self.autok_widgets:
            w.setEnabled(not fixed and not busy)

    def _update_engine_enabled(self, *_args) -> None:
        mini = self.rb_minibatch.isChecked()
        self.spin_batch.setEnabled(mini)
        self.spin_ninit.setEnabled(not mini)
        self.lbl_engine_help.setText(sentence_lines(ENGINE_HELP["minibatch" if mini else "full"]))

    def _update_normalization_help(self, *_args) -> None:
        key = self.cmb_normalization.currentData() or "standard"
        self.lbl_norm_help.setText(sentence_lines(NORMALIZATION_HELP[key]))

    def _update_autok_preview(self, *_args) -> None:
        s = AppSettings(autok_min=self.spin_kmin.value(), autok_max=self.spin_kmax.value(),
                        autok_step=self.spin_kstep.value())
        values = s.autok_candidates_preview()
        if not values:
            self.lbl_autok_candidates.setText("The maximum must be greater than or equal to the minimum.")
            return
        shown = ", ".join(format_int(v) for v in values) if len(values) <= 12 else \
            f"{', '.join(format_int(v) for v in values[:5])}, ..., {', '.join(format_int(v) for v in values[-2:])}"
        self.lbl_autok_candidates.setText(f"Will evaluate {format_int(len(values))} number(s) of folders: {shown}")

    def _update_sample_memory(self, *_args) -> None:
        songs = self._db_rows or 0
        sample = self.spin_sample.value()
        if songs <= 0:
            reference = sample or 10_000
            text = f"≈ {format_byte_size(estimate_silhouette_memory(reference, reference))} " \
                   f"per evaluation (for {format_int(reference)} files)"
        else:
            text = f"≈ {format_byte_size(estimate_silhouette_memory(sample, songs))} per evaluation " \
                   f"({format_int(songs)} files in the database)"
        self.lbl_sample_memory.setText(text)

    # ==================================================================
    # FOLDERS, DRAG AND DROP, RECENTS
    # ==================================================================
    def _browse_into(self, edit: QLineEdit, title: str) -> str | None:
        folder = QFileDialog.getExistingDirectory(self, title, edit.text() or str(Path.home()))
        if folder:
            edit.setText(str(Path(folder)))
            return folder
        return None

    def browse_input_dir(self) -> None:
        folder = self._browse_into(self.txt_input, "Select Input Folder")
        if folder:
            self._on_input_folder_set(folder)

    def browse_output_dir(self) -> None:
        self._browse_into(self.txt_output, "Select Output Folder")

    def _browse_ffmpeg(self) -> None:
        filt = "FFmpeg (ffmpeg.exe);;Executables (*.exe);;All Files (*)" if os.name == "nt" else "All Files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Select FFmpeg Executable", self.txt_ffmpeg.text(), filt)
        if path:
            self.txt_ffmpeg.setText(str(Path(path)))
            self.refresh_status_bar()

    def _on_input_folder_set(self, folder: str) -> None:
        self.txt_input.setText(str(Path(folder)))
        self.settings.add_recent_input_dir(folder)
        self.log("info", f"[FOLDER] Input folder: {folder}")
        self._schedule_save()

    def _rebuild_recent_menu(self) -> None:
        self.menu_recent.clear()
        if not self.settings.recent_input_dirs:
            self.menu_recent.addAction("(empty)").setEnabled(False)
            return
        for i, path in enumerate(self.settings.recent_input_dirs, start=1):
            safe = path.replace("&", "&&")  # A literal '&' in a path must not become an accelerator.
            label = f"&{i % 10}  {safe}" if i <= 10 else safe
            act = self.menu_recent.addAction(label, lambda p=path: self._open_recent(p))
            act.setToolTip(path)
        self.menu_recent.addSeparator()
        self.menu_recent.addAction(ICONS.get("clear"), "&Clear Recent Folders", self._clear_recents)

    def _open_recent(self, path: str) -> None:
        if not Path(path).is_dir():
            self.show_error("Folder Not Found", f"This folder no longer exists:\n{path}")
            self.settings.recent_input_dirs = [p for p in self.settings.recent_input_dirs if p != path]
            return
        self._on_input_folder_set(path)

    def _clear_recents(self) -> None:
        self.settings.recent_input_dirs = []
        self._schedule_save()

    def dragEnterEvent(self, event):
        if not self.is_busy and dropped_folder(event.mimeData()):
            self.txt_input.set_drag_active(True)
            self.statusBar().showMessage("Drop the folder to use it as the input folder", 3000)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if not self.is_busy and dropped_folder(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.txt_input.set_drag_active(False)

    def dropEvent(self, event):
        self.txt_input.set_drag_active(False)
        folder = dropped_folder(event.mimeData())
        if folder and not self.is_busy:
            self._on_input_folder_set(folder)
            event.acceptProposedAction()
        else:
            event.ignore()

    def open_path(self, path: str) -> None:
        path = display_path(path) if path else path  # Explorer does not open '\\?\' long paths.
        if not path or not Path(path).exists():
            self.show_error("Folder Not Found", f"This path does not exist:\n{path or '(empty)'}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path))))

    def open_input_in_explorer(self) -> None:
        self.open_path(self.collect_settings().resolved().input_dir)

    def open_output_in_explorer(self) -> None:
        target = self.last_run_dir if self.last_run_dir and self.last_run_dir.exists() else \
            self.collect_settings().resolved().output_dir
        self.open_path(str(target))

    def open_cache_folder(self) -> None:
        self.open_path(str(self.collect_settings().effective_cache_db_path.parent))

    def select_cache_db(self) -> None:
        if self._block_if_busy():
            return
        start = str(self.collect_settings().effective_cache_db_path)
        path, _ = QFileDialog.getSaveFileName(self, "Select Database File", start,
                                              "SQLite Database (*.db);;All Files (*)",
                                              options=QFileDialog.DontConfirmOverwrite)
        if path:
            self.set_database_path(path)

    def set_database_path(self, path: str) -> None:
        self.txt_db_path.setText(str(Path(path)))
        self.collect_settings()
        self.db_guard.acquire(self.settings.effective_cache_db_path)
        self.log("info", f"[DATABASE] Database file: {path}")
        self._detect_last_backup()
        self.refresh_status_bar()

    # ---------------- Extensions ----------------
    def _set_all_ext(self, value: bool) -> None:
        for cb in self.chk_ext.values():
            cb.setChecked(value)

    def _reset_ext_defaults(self) -> None:
        defaults = set(AppSettings().enabled_extensions)
        for ext, cb in self.chk_ext.items():
            cb.setChecked(ext in defaults)
        self.lst_custom_ext.clear()
        self._schedule_save()

    def add_custom_extension(self) -> bool:
        try:
            ext = normalize_extension(self.txt_custom_ext.text())
        except ValueError as ex:
            self.show_error("Invalid Extension", str(ex))
            return False
        existing = {self.lst_custom_ext.item(i).text() for i in range(self.lst_custom_ext.count())}
        if ext in self.chk_ext:
            self.chk_ext[ext].setChecked(True)
        elif ext not in existing:
            self.lst_custom_ext.addItem(ext)
            self.log("info", f"[FILTER] Custom extension added: {ext}")
        self.txt_custom_ext.clear()
        self._schedule_save()
        return True

    def remove_custom_extension(self) -> None:
        for item in self.lst_custom_ext.selectedItems():
            self.lst_custom_ext.takeItem(self.lst_custom_ext.row(item))
        self._schedule_save()

    # ==================================================================
    # MESSAGE HELPERS
    # ==================================================================
    def show_error(self, title: str, message: str) -> None:
        self.log("error", f"[ERROR] {title}: {message}")
        QMessageBox.critical(self, title, sentence_lines(message))

    def show_info(self, title: str, message: str) -> None:
        QMessageBox.information(self, title, sentence_lines(message))

    def ask_yes_no(self, title: str, message: str, default_no: bool = True) -> bool:
        res = QMessageBox.question(self, title, sentence_lines(message), QMessageBox.Yes | QMessageBox.No,
                                   QMessageBox.No if default_no else QMessageBox.Yes)
        return res == QMessageBox.Yes

    def ask_choice(self, title: str, message: str, choices: list[str], icon=QMessageBox.Question,
                   default_index: int = -1) -> int:
        """Message box with custom buttons; returns the chosen index or -1 when cancelled."""
        box = QMessageBox(icon, title, sentence_lines(message), parent=self)
        buttons = [box.addButton(text, QMessageBox.AcceptRole) for text in choices]
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(buttons[default_index] if default_index >= 0 else cancel)
        box.exec()
        clicked = box.clickedButton()
        return buttons.index(clicked) if clicked in buttons else -1

    # ==================================================================
    # TASK EXECUTION
    # ==================================================================
    @property
    def is_busy(self) -> bool:
        return self.worker is not None

    def _block_if_busy(self) -> bool:
        if self.is_busy:
            QMessageBox.warning(self, "Task Running", "Another task is running.\n"
                                                      "Wait for it to finish, or cancel it first.")
            return True
        return False

    def _set_busy(self, busy: bool) -> None:
        for w in (self.txt_input, self.txt_output, self.btn_browse_input, self.btn_browse_output, self.chk_recursive,
                  self.rb_fixed, self.rb_auto, self.cmb_output_mode, self.btn_all, self.btn_analyze, self.btn_group,
                  self.btn_run_autok, self.btn_apply_k, self.btn_execute_output, self.settings_content,
                  self.advanced_content):
            w.setEnabled(not busy)
        if not busy:
            self.btn_execute_output.setEnabled(self.preview_assignment is not None)
        for act in (self.act_select_input, self.act_select_output, self.act_db_select, self.act_db_stats,
                    self.act_db_verify, self.act_db_backup, self.act_db_restore, self.act_db_vacuum,
                    self.act_db_prune, self.act_db_delete, self.act_all, self.act_analyze, self.act_group,
                    self.act_preview, self.act_autok, self.act_restore_defaults, self.menu_recent.menuAction()):
            act.setEnabled(not busy)
        for key in ("input", "analyze", "autok", "preview", "group", "delete"):
            self.tb_actions[key].setEnabled(not busy)
        for w in (self.btn_pause, self.btn_cancel):
            w.setEnabled(busy)
        for act in (self.act_pause, self.act_cancel, self.tb_actions["pause"], self.tb_actions["cancel"],
                    self.tray_act_pause, self.tray_act_cancel):
            act.setEnabled(busy)
        if not busy:
            self._update_pause_ui(False)
        self._update_k_mode_enabled()

    def _update_pause_ui(self, paused: bool) -> None:
        name, text = ("resume", "Resume") if paused else ("pause", "Pause")
        icon = ICONS.get(name)
        self.act_pause.setText(f"&{text}")
        self.act_pause.setIcon(icon)
        self.act_pause.setProperty("iconName", name)
        self.tb_actions["pause"].setText(text)
        self.tb_actions["pause"].setIcon(icon)
        self.tb_actions["pause"].setProperty("iconName", name)
        self.tray_act_pause.setText(text)
        self.tray_act_pause.setIcon(icon)
        self.btn_pause.setText(text)
        self.btn_pause.setObjectName("resumeButton" if paused else "pauseButton")
        self.btn_pause.setIcon(icon_for(self.btn_pause, name))
        self.btn_pause.setProperty("iconName", name)
        self.btn_pause.style().unpolish(self.btn_pause)
        self.btn_pause.style().polish(self.btn_pause)

    def _launch(self, worker: TaskWorker, on_finished, kind: str) -> None:
        self.worker = worker
        self.current_kind = kind
        self.current_progress = (0, 0, "")
        self._phase_name = ""
        self._final_state = "running"
        self._finish_cb = on_finished
        worker.log.connect(self.log)
        worker.progress.connect(self._on_progress)
        worker.status.connect(self.set_state)
        worker.backupDone.connect(self._on_backup_created)
        worker.finished.connect(self._on_worker_finished)
        worker.failed.connect(self._on_task_failed)
        worker.cancelled.connect(self._on_task_cancelled)
        worker.done.connect(self._on_task_done)
        self._set_busy(True)
        status = KIND_STATUS.get(kind, "Working...")
        self.set_state(status)
        self.lbl_phase.setText(status.rstrip("."))
        self.lbl_progress.setText("")
        self.progress.set_state("running")
        self.progress.setRange(0, 0)
        self.taskbar.set_state(int(self.winId()), "indeterminate")
        if self.chk_prevent_sleep.isChecked():
            set_prevent_sleep(True)
        self.thread = start_worker(worker, self)

    def start_task(self, request: TaskRequest, on_finished) -> None:
        worker = TaskWorker(request, embedder_factory=self.embedder_factory, decoder=self.decoder)
        self._launch(worker, on_finished, request.kind)

    def start_job(self, job, on_finished, kind: str, state_text: str = "") -> None:
        self._launch(TaskWorker(job=job), on_finished, kind)
        if state_text:
            self.set_state(state_text)
            self.lbl_phase.setText(state_text.rstrip("."))

    @Slot(object)
    def _on_worker_finished(self, result) -> None:
        """Always runs in the GUI thread (bound QObject slot), then dispatches to the step callback."""
        cb, self._finish_cb = self._finish_cb, None
        if cb is not None:
            cb(result)

    def _progress_detail(self, phase: str, done: int, total: int, elapsed: float) -> str:
        unit = PHASE_UNITS.get(phase, "items")
        if total <= 0:
            return f"{format_int(done)} {unit} | Elapsed {format_eta(elapsed)}" if done else \
                f"Elapsed {format_eta(elapsed)}"
        eta = format_eta(elapsed / done * (total - done)) if done > 0 else "--:--:--"
        return (f"{format_int(done)} / {format_int(total)} {unit} ({format_percent(done, total)}) | "
                f"Elapsed {format_eta(elapsed)} | Remaining {eta}")

    def _on_progress(self, phase: str, done: int, total: int) -> None:
        now = time.monotonic()
        if phase != self._phase_name:
            self._phase_name = phase
            self._phase_start = now
        self.current_progress = (done, total, phase)
        elapsed = now - self._phase_start
        paused = bool(self.worker and self.worker.control.is_paused)
        hwnd = int(self.winId())
        if total <= 0:
            self.progress.setRange(0, 0)
            title = APP_TITLE
            self.taskbar.set_state(hwnd, "indeterminate")
        else:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            pct = format_percent(done, total)
            self.progress.setFormat(pct)
            title = f"[{pct}] {APP_TITLE}"
            self.taskbar.set_state(hwnd, "paused" if paused else "normal")
            self.taskbar.set_value(hwnd, done, total)
        detail = self._progress_detail(phase, done, total, elapsed)
        self.lbl_phase.setText(phase + (" (paused)" if paused else ""))
        self.lbl_progress.setText(detail)
        self.setWindowTitle(title)
        self.tray.setToolTip(f"{APP_NAME}\n{phase}\n{detail}")

    def _finish_progress(self, state: str, headline: str) -> None:
        """Keeps the last progress value, colors the bar by state and writes a clear final status."""
        self._final_state = state
        done, total, phase = self.current_progress
        if self.progress.maximum() == 0:  # Indeterminate phase: show an empty bar in the final color.
            self.progress.setRange(0, 1)
            self.progress.setValue(1 if state == "done" else 0)
            self.progress.setFormat("100%" if state == "done" else "")
        self.progress.set_state(state)
        self.lbl_phase.setText(headline)
        if total > 0:
            unit = PHASE_UNITS.get(phase, "items")
            where = "Completed" if state == "done" else "Stopped at"
            self.lbl_progress.setText(f"{phase}: {where} {format_int(done)} / {format_int(total)} {unit} "
                                      f"({format_percent(done, total)})")
        elif state != "done":
            self.lbl_progress.setText(f"{phase}: stopped." if phase else "")
        hwnd = int(self.winId())
        if state == "done":
            self.taskbar.set_state(hwnd, "none")
        else:
            self.taskbar.set_state(hwnd, "error" if state == "error" else "paused")
            if total <= 0:
                self.taskbar.set_value(hwnd, 1, 1)

    def _on_task_failed(self, message: str, tb: str) -> None:
        self._run_success = False
        self._next_step = None
        self._finish_progress("error", "Failed: the task stopped because of an error")
        self.log("error", f"[ERROR] {message}")
        self.log("debug", tb.rstrip())
        if not self._shutting_down:
            QMessageBox.critical(self, "Task Failed", sentence_lines(message))

    def _on_task_cancelled(self, result) -> None:
        self._run_success = False
        self._next_step = None
        self._finish_progress("cancelled", "Cancelled by the user. All progress was saved.")
        self.log("warn", "[CANCELLED] The task was stopped by the user. All progress was saved to the database.")
        if isinstance(result, TaskResult):
            self._absorb_result(result)
            if result.autok is not None:
                self._populate_autok(result.autok)
            if result.group is not None:
                self._populate_clusters(result.group.assignment, result.group.mode == "preview")

    def _on_task_done(self) -> None:
        set_prevent_sleep(False)
        if self.thread is not None:
            self.thread.wait(30_000)  # run() has returned; the thread loop exits immediately.
            self.thread.deleteLater()
        self.worker = None
        self.thread = None
        self.current_kind = None
        self.setWindowTitle(APP_TITLE)
        self.tray.setToolTip(APP_TITLE)
        self._set_busy(False)
        self.db_guard.acquire(self.collect_settings().effective_cache_db_path)
        self.refresh_status_bar()
        if self._exit_after_task:
            self._finish_safe_shutdown()
            return
        step, self._next_step = self._next_step, None
        if step is not None:
            QTimer.singleShot(0, step)
            return
        self._end_pipeline()

    def _end_pipeline(self) -> None:
        """Final state after the last step of a pipeline (or after a cancelled confirmation)."""
        if self._final_state == "running":
            if self._run_success:
                self._finish_progress("done", "Completed successfully")
            else:
                self._finish_progress("cancelled", "Cancelled. Nothing else was done.")
        self.set_state("Ready")
        QApplication.alert(self)
        if self._pipeline_active:
            self._pipeline_active = False
            if self._run_success:
                self._perform_when_finished()

    def toggle_pause(self) -> None:
        if not self.worker:
            return
        paused = self.worker.control.toggle_pause()
        self._update_pause_ui(paused)
        self.set_state("Paused" if paused else KIND_STATUS.get(self.current_kind, "Working..."))
        self.progress.set_state("paused" if paused else "running")
        self.taskbar.set_state(int(self.winId()), "paused" if paused else "normal")
        self.log("warn" if paused else "info",
                 "[PAUSE] Task paused (the file being processed finishes first)." if paused
                 else "[RESUME] Task resumed.")
        self.lbl_phase.setText(self._phase_name + (" (paused)" if paused else ""))

    def cancel_task(self) -> None:
        if not self.worker:
            return
        self._next_step = None
        self._pipeline_active = False
        self.set_state("Cancelling: finishing the current file...")
        self.log("warn", "[CANCEL] Stopping safely after the current file...")
        self.worker.control.stop()

    def _absorb_result(self, result: TaskResult) -> None:
        if result.scan is not None:
            self.last_scan = result.scan
        if result.last_backup:
            self._on_backup_created(result.last_backup)
        if result.issues:
            seen = {(i.kind, i.path) for i in self.issues}
            for issue in result.issues:
                if (issue.kind, issue.path) not in seen:
                    self.issues.append(issue)
                    seen.add((issue.kind, issue.path))
            self._refresh_issue_table()

    # ==================================================================
    # PRE-FLIGHT VALIDATION (FAIL-FAST)
    # ==================================================================
    def _make_pre_destructive_backup(self, s: AppSettings, reason: str) -> bool:
        """Creates a backup before a destructive operation when enabled. Returns False if the user aborts."""
        if not s.backup_before_destructive or not s.effective_cache_db_path.is_file():
            return True
        try:
            path = cache_db.backup_database(s.effective_cache_db_path, s.effective_backup_folder,
                                            s.backup_max_keep, tag=reason)
            self.log("ok", f"[BACKUP] Safety backup before {reason}: {path}")
            self._on_backup_created(str(path))
            return True
        except Exception as ex:  # noqa: BLE001
            self.log("error", f"[BACKUP] The safety backup before {reason} failed: {ex}")
            return self.ask_yes_no("Backup Failed", f"The safety backup before {reason} failed:\n{ex}\n\n"
                                                    "Continue WITHOUT a backup?")

    def _backup_or_abort(self, s: AppSettings, reason: str) -> None:
        if not self._make_pre_destructive_backup(s, reason):
            raise RuntimeError(f"The {reason} was cancelled because the safety backup failed.")

    def confirm_db_reset(self, diffs) -> bool:
        lines = "\n".join(f"  • {k}: {old!r}  ->  {new!r}" for k, old, new in diffs)
        msg = ("These analysis settings changed since the database was built:\n\n"
               f"{lines}\n\nKeeping the existing database would mix incompatible acoustic fingerprints and "
               "ruin the grouping quality.\n\nDelete the database (.db, -wal, -shm and .config.json) and start "
               "from scratch, or cancel without touching it?")
        return self.ask_choice("Database Configuration Changed", msg, ["Delete and Start Fresh"],
                               QMessageBox.Warning) == 0

    def confirm_key_conversion(self, old_mode: str, new_mode: str) -> int:
        """0 = convert keys, 1 = delete and start fresh, -1 = cancel."""
        msg = (f"The file identification key changed:\n\n  From: {KEY_MODE_LABELS.get(old_mode, old_mode)}\n"
               f"  To:     {KEY_MODE_LABELS.get(new_mode, new_mode)}\n\n"
               "The existing fingerprints can be converted to the new keys WITHOUT analyzing the files again (only "
               "files found in the current input folder can be converted).\n\nWhat do you want to do?")
        return self.ask_choice("File Identification Key Changed", msg,
                               ["Convert Existing Keys", "Delete and Start Fresh"], QMessageBox.Question, 0)

    def ensure_cache_consistency(self, s: AppSettings, retry=None) -> bool:
        params = AudioParams.from_settings(s)
        db, cfg = s.effective_cache_db_path, s.effective_cache_config_path
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.db_guard.release()
            report = cache_db.evaluate_cache_consistency(db, cfg, params, s.active_extensions, self.log,
                                                         before_upgrade=lambda: self._backup_or_abort(s, "upgrade"))
        except Exception as ex:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self.show_error("Database Error", f"The database could not be validated:\n{ex}")
            return False
        finally:
            if QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()
            self.db_guard.acquire(db)
        if report.ok:
            if report.upgrade_steps or report.config_recreated:
                self.log("warn", f"[DATABASE] {report.message}")
            return True
        for k, old, new in report.diffs:
            self.log("warn", f"[DATABASE] Setting changed: {k}: {old!r} -> {new!r}")
        key_only = len(report.diffs) == 1 and report.diffs[0][0] == "cache_key_mode" \
            and report.diffs[0][1] in KEY_MODES and report.diffs[0][2] in KEY_MODES
        if key_only and retry is not None:
            choice = self.confirm_key_conversion(report.diffs[0][1], report.diffs[0][2])
            if choice == 0:
                if not self._make_pre_destructive_backup(s, "key conversion"):
                    return False
                self._start_rekey(s, report.diffs[0][1], retry)
                return False
            if choice < 0:
                self.log("warn", "[CANCELLED] The database was left untouched.")
                return False
        elif not self.confirm_db_reset(report.diffs):
            self.log("warn", "[CANCELLED] The database was left untouched. Restore the previous settings to keep "
                             "using it.")
            return False
        if not self._make_pre_destructive_backup(s, "reset"):
            return False
        self.db_guard.release()
        cache_db.reset_cache(db, cfg, params)
        self.log("ok", "[DATABASE] The old database was deleted. Starting fresh with the new configuration.")
        self.refresh_status_bar()
        return True

    def _start_rekey(self, s: AppSettings, old_mode: str, retry) -> None:
        if not s.input_dir or not Path(s.resolved().input_dir).is_dir():
            self.show_error("Input Folder Required", "Select an existing input folder:\n"
                                                     "only its files can be converted to the new keys.")
            return

        def done(result: TaskResult) -> None:
            self._absorb_result(result)
            self._run_success = True
            if result.rekey is not None:
                self._next_step = retry

        self._pipeline_active = False
        self.start_task(TaskRequest("rekey", copy.deepcopy(s), old_key_mode=old_mode), done)

    def preflight(self, need_output: bool, need_analysis: bool = False, output_mode: str | None = None,
                  retry=None):
        """Validates everything before a task starts. Returns a settings snapshot or None."""
        if self._block_if_busy():
            return None
        s = self.collect_settings()
        errors = s.validate()
        if errors:
            self.show_error("Invalid Settings", "\n".join(f"• {e}" for e in errors))
            return None
        if not s.input_dir:
            self.show_error("Input Folder Required", "Select a folder with audio files first.")
            return None
        r = s.resolved()  # Relative paths ('.\\..\\Music') and %VARIABLES% -> absolute paths.
        input_path = Path(r.input_dir)
        if not input_path.is_dir():
            self.show_error("Input Folder Not Found", f"The input folder does not exist:\n{input_path}")
            return None
        mode = output_mode or s.output_mode
        if need_output and mode != "preview":
            if not s.output_dir:
                self.show_error("Output Folder Required", "Select the output folder first.")
                return None
            out, inp = Path(r.output_dir), input_path
            if out == inp:
                self.show_error("Invalid Output Folder", "The output folder cannot be the input folder.")
                return None
            if s.recursive_scan and inp in out.parents:
                excluded = {n.lower() for n in parse_excluded_folders(s.excluded_folders)}
                if not any(part.lower() in excluded for part in out.relative_to(inp).parts):
                    self.show_error("Invalid Output Folder",
                                    "The output folder is inside the input folder and subfolders are scanned.\n"
                                    "Future scans would pick up the copied files.\n\n"
                                    "Choose a folder outside the input folder, or add its name to "
                                    "'Excluded Folder Names' in Settings.")
                    return None
        db_parent = s.effective_cache_db_path.parent
        if not db_parent.exists():
            try:
                db_parent.mkdir(parents=True, exist_ok=True)
            except OSError as ex:
                self.show_error("Database Folder", f"The database folder cannot be created:\n{db_parent}\n\n{ex}")
                return None
        needs_ffmpeg = need_analysis or s.cache_key_mode != self._saved_key_mode(s)
        if needs_ffmpeg:
            ffmpeg = detect_ffmpeg(r.ffmpeg_path)
            if ffmpeg:
                configure_ffmpeg(ffmpeg)
            elif r.ffmpeg_path:
                self.show_error("FFmpeg Not Found", f"The configured FFmpeg executable does not exist:\n"
                                                    f"{r.ffmpeg_path}")
                return None
            elif need_analysis and not self.ask_yes_no(
                    "FFmpeg Not Found", "FFmpeg was not found on the system PATH.\n\nMP3, FLAC, WAV, OGG and Opus "
                                        "files are decoded without it, but M4A, AAC, WMA, APE, WavPack and similar "
                                        "formats will fail.\n\nContinue anyway?"):
                return None
        if not self.ensure_cache_consistency(s, retry):
            return None
        s.add_recent_input_dir(r.input_dir)
        self.save_settings_now()
        return copy.deepcopy(s)

    @staticmethod
    def _saved_key_mode(s: AppSettings) -> str | None:
        return cache_db.read_saved_key_mode(s.effective_cache_config_path) or s.cache_key_mode

    def confirm_move(self) -> bool:
        return self.ask_choice("Confirm Move", "The output mode is 'Move'.\n\nThe ORIGINAL audio files will be "
                                               "MOVED out of the input folder into the cluster folders.\n\n"
                                               "Are you sure?", ["Move Files"], QMessageBox.Warning) == 0

    def resolve_run_dir(self, s: AppSettings, k: int, mode: str):
        """Returns (run_dir, clean) or None if cancelled. Only the run folder can be renamed, never audio files."""
        if mode == "preview":
            return None, False
        base_dir = Path(s.resolved().output_dir)
        if s.output_collision_policy == "rename":
            return resolve_output_run_dir(base_dir, k, "rename"), False
        target = base_dir / run_folder_base_name(k)
        if not target.exists():
            return target, False
        renamed = resolve_output_run_dir(base_dir, k, "rename")
        merge_label = "Merge (Skip Existing Files)" if s.output_collision_policy == "skip" else \
            "Merge (Overwrite Existing Files)"
        choice = self.ask_choice(
            "Output Folder Exists",
            f"The output folder already exists:\n{target}\n\nWhat do you want to do?\n"
            "(Audio file names are never renamed.)",
            [f"Create Renamed Folder '{renamed.name}'", "Clean and Overwrite", merge_label])
        if choice == 0:
            return renamed, False
        if choice == 1:
            if not self.ask_yes_no("Clean Folder", f"EVERYTHING inside this folder will be deleted:\n{target}\n\n"
                                                   "Continue?"):
                return None
            return target, True
        if choice == 2:
            return target, False
        return None

    # ==================================================================
    # HIGH-LEVEL ACTIONS
    # ==================================================================
    def _begin_pipeline(self) -> None:
        self._pipeline_active = True
        self._run_success = False
        self.issues = []
        self._refresh_issue_table()

    def run_all_in_one(self) -> None:
        s = self.preflight(need_output=True, need_analysis=True, retry=self.run_all_in_one)
        if s is None:
            return
        if s.output_mode == "move" and not self.confirm_move():
            return
        self._begin_pipeline()
        self.log("info", "=" * 90)
        self.log("info", "[ALL-IN-ONE] Analyze pending files, then group them.")
        self.start_task(TaskRequest("analyze", s), lambda r: self._after_analyze(r, s, then_group=True))

    def run_analyze_only(self) -> None:
        s = self.preflight(need_output=False, need_analysis=True, retry=self.run_analyze_only)
        if s is None:
            return
        self._begin_pipeline()
        self.start_task(TaskRequest("analyze", s), lambda r: self._after_analyze(r, s, then_group=False))

    def run_group_only(self, output_mode: str | None = None) -> None:
        retry = (lambda: self.run_group_only(output_mode)) if output_mode else self.run_group_only
        s = self.preflight(need_output=True, output_mode=output_mode, retry=retry)
        if s is None:
            return
        if output_mode:
            s.output_mode = output_mode
        if s.output_mode == "move" and not self.confirm_move():
            return
        self._begin_pipeline()
        self._continue_to_grouping(s, None)

    def run_preview(self) -> None:
        self.run_group_only(output_mode="preview")

    def run_autok_now(self) -> None:
        s = self.preflight(need_output=False, retry=self.run_autok_now)
        if s is None:
            return
        self._pipeline_active = False
        self._run_success = False
        self.start_task(TaskRequest("autok", s), lambda r: self._after_autok(r, s, proceed=False))

    def _after_analyze(self, result: TaskResult, s: AppSettings, then_group: bool) -> None:
        self._absorb_result(result)
        self._run_success = True
        if then_group and result.scan and result.scan.files:
            self._next_step = lambda: self._continue_to_grouping(s, result.scan)

    def _continue_to_grouping(self, s: AppSettings, scan) -> None:
        if s.cluster_mode == "auto":
            self.start_task(TaskRequest("autok", s, scan=scan), lambda r: self._after_autok(r, s, proceed=True))
        else:
            self._start_group(s, s.fixed_k, scan)

    def _after_autok(self, result: TaskResult, s: AppSettings, proceed: bool) -> None:
        self._absorb_result(result)
        self._populate_autok(result.autok)
        self._run_success = True
        if not proceed or result.autok is None:
            self.tabs.setCurrentIndex(1)
            self.results_tabs.setCurrentIndex(0)
            return
        best = result.autok.best_k
        if s.auto_unattended:
            self.log("ok", f"[AUTO-K] Unattended mode: applying the best number of folders ({format_int(best)}).")
            self._next_step = lambda: self._start_group(s, best, result.scan)
        else:
            self._next_step = lambda: self._confirm_autok_and_group(s, best, result.scan)

    def confirm_autok_choice(self, best_k: int) -> int | None:
        """Asks the user to confirm the recommended K. Returns K or None if cancelled."""
        self.tabs.setCurrentIndex(1)
        self.results_tabs.setCurrentIndex(0)
        selected = self._selected_autok_k()
        choices = [f"Use the Best: {format_int(best_k)} Folders"]
        if selected and selected != best_k:
            choices.append(f"Use the Selected Row: {format_int(selected)} Folders")
        idx = self.ask_choice("Confirm the Number of Folders",
                              f"Auto-K recommends {format_int(best_k)} folders (highest Silhouette score).\n\n"
                              "Review the ranking in 'Results and Inspector', then confirm to start the output.",
                              choices, default_index=0)
        if idx == 0:
            return best_k
        if idx == 1:
            return selected
        return None

    def _confirm_autok_and_group(self, s: AppSettings, best_k: int, scan) -> None:
        k = self.confirm_autok_choice(best_k)
        if k is None:
            self.log("warn", "[AUTO-K] Output cancelled by the user. The ranking is still available.")
            self._pipeline_active = False
            self._run_success = False
            self._end_pipeline()
            return
        self._start_group(s, k, scan)

    def _start_group(self, s: AppSettings, k: int, scan, assignment: ClusterAssignment | None = None,
                     mode: str | None = None) -> None:
        mode = mode or s.output_mode
        resolved = self.resolve_run_dir(s, k, mode)
        if resolved is None:
            self.log("warn", "[OUTPUT] Cancelled by the user. Nothing was written.")
            self._pipeline_active = False
            self._run_success = False
            self._end_pipeline()
            return
        run_dir, clean = resolved
        req = TaskRequest("group", s, scan=scan, k=k, output_mode=mode, assignment=assignment,
                          run_dir=run_dir, clean_run_dir=clean)
        self.start_task(req, self._after_group)

    def _after_group(self, result: TaskResult) -> None:
        self._absorb_result(result)
        self._run_success = True
        g = result.group
        if g is None:
            return
        if g.run_dir is not None:
            self.last_run_dir = g.run_dir
        self._populate_clusters(g.assignment, g.mode == "preview")
        self.tabs.setCurrentIndex(1)
        self.results_tabs.setCurrentIndex(1)

    def execute_preview_output(self) -> None:
        if self.preview_assignment is None:
            self.show_error("No Preview", "Run 'Preview Groups (Dry-Run)' first.")
            return
        idx = self.ask_choice("Write Output", "How do you want to write the previewed folders to disk?",
                              [OUTPUT_MODE_LABELS["copy"], OUTPUT_MODE_LABELS["move"], OUTPUT_MODE_LABELS["m3u8"]],
                              default_index=0)
        if idx < 0:
            return
        mode = ("copy", "move", "m3u8")[idx]
        s = self.preflight(need_output=True, output_mode=mode)
        if s is None:
            return
        if mode == "move" and not self.confirm_move():
            return
        s.output_mode = mode
        self._pipeline_active = True
        self._run_success = False
        a = self.preview_assignment
        self._start_group(s, a.k, self.last_scan, assignment=a, mode=mode)

    def _perform_when_finished(self) -> None:
        action = self.cmb_when_finished.currentData()
        if action == "sound":
            play_notification_sound()
        elif action == "open_output":
            self.open_output_in_explorer()
        elif action in ("sleep", "shutdown"):
            label = "Sleep" if action == "sleep" else "Shut Down"
            dlg = CountdownDialog(label, 60, self)
            if dlg.exec():
                self.log("warn", f"[POWER] {label} requested.")
                self.save_settings_now()
                (sleep_pc if action == "sleep" else shutdown_pc)()
            else:
                self.log("info", f"[POWER] {label} cancelled by the user.")

    # ==================================================================
    # RESULTS: AUTO-K TABLE
    # ==================================================================
    def _populate_autok(self, outcome) -> None:
        if outcome is None:
            return
        self.last_ranked = outcome.ranked
        t = self.tbl_autok
        t.setSortingEnabled(False)
        t.setRowCount(0)
        self.bar_delegate.max_value = max(max((r.silhouette for r in outcome.ranked), default=0.0), 1e-6)
        for r in outcome.ranked:
            row = t.rowCount()
            t.insertRow(row)
            t.setItem(row, 0, NumericTableItem(format_int(r.rank), r.rank))
            t.setItem(row, 1, NumericTableItem(format_int(r.k), r.k))
            t.setItem(row, 2, NumericTableItem(f"{r.silhouette:+.4f}", r.silhouette))
            t.setItem(row, 3, NumericTableItem("", r.silhouette))
            t.setItem(row, 4, NumericTableItem(f"{r.inertia:,.0f}", r.inertia))
            t.setItem(row, 5, NumericTableItem(f"{r.seconds:,.2f}", r.seconds))
            notes = text_item(r.notes_text)
            if "BEST" in r.notes:
                f = notes.font()
                f.setBold(True)
                notes.setFont(f)
            t.setItem(row, 6, notes)
            for col, tip in enumerate(AUTOK_COLUMN_TIPS):  # Every cell has its own (stable) tooltip.
                t.item(row, col).setToolTip(format_tooltip(tip))
        t.setSortingEnabled(True)
        t.sortItems(2, Qt.DescendingOrder)
        self._apply_autok_filter()
        best = outcome.ranked[0]
        elbow = f" | Elbow point: {format_int(outcome.elbow_k)} folders" if outcome.elbow_k is not None else ""
        partial = " (interrupted)" if not outcome.completed else ""
        self.lbl_autok_summary.setText(f"Evaluated {format_int(len(outcome.ranked))} number(s) of folders{partial}. "
                                       f"<b>Best: {format_int(best.k)} folders</b> "
                                       f"(Silhouette {best.silhouette:+.4f}){elbow}")

    def _apply_autok_filter(self, *_args) -> None:
        top10 = self.cmb_autok_filter.currentData() == "top10"
        for row in range(self.tbl_autok.rowCount()):
            item = self.tbl_autok.item(row, 0)
            rank = int(item.data(Qt.UserRole)) if item else 0
            self.tbl_autok.setRowHidden(row, top10 and rank > 10)

    def _selected_autok_k(self) -> int | None:
        model = self.tbl_autok.selectionModel()
        rows = model.selectedRows() if model else []
        if not rows:
            return None
        item = self.tbl_autok.item(rows[0].row(), 1)
        return int(item.data(Qt.UserRole)) if item else None

    def apply_selected_k(self) -> None:
        k = self._selected_autok_k()
        if k is None:
            self.show_info("Apply Selected K", "Select a row of the Auto-K ranking first.")
            return
        self.rb_fixed.setChecked(True)
        self.spin_k.setValue(k)
        self.log("ok", f"[AUTO-K] Fixed number of folders set to {format_int(k)}.")
        self.tabs.setCurrentIndex(0)

    # ==================================================================
    # RESULTS: CLUSTER EXPLORER
    # ==================================================================
    def _populate_clusters(self, assignment: ClusterAssignment, is_preview: bool) -> None:
        self.current_assignment = assignment
        self.preview_assignment = assignment if is_preview else None
        self.btn_execute_output.setEnabled(is_preview and not self.is_busy)
        self._size_cache: dict[str, int] = {}
        t = self.tbl_clusters
        t.setSortingEnabled(False)
        t.setRowCount(0)
        total_bytes = 0
        for name in sorted(assignment.clusters):
            files = assignment.clusters[name]
            size = 0
            for fp in files:
                try:
                    b = Path(fp).stat().st_size
                except OSError:
                    b = 0
                self._size_cache[str(fp)] = b
                size += b
            total_bytes += size
            row = t.rowCount()
            t.insertRow(row)
            t.setItem(row, 0, text_item(name))
            t.setItem(row, 1, NumericTableItem(format_int(len(files)), len(files)))
            t.setItem(row, 2, NumericTableItem(format_byte_size(size), size))
        t.setSortingEnabled(True)
        t.sortItems(0, Qt.AscendingOrder)
        kind = "Preview (Dry-Run, nothing written)" if is_preview else "Output"
        self.lbl_cluster_summary.setText(f"{kind}: {format_int(assignment.total_files)} file(s) in "
                                         f"{format_int(assignment.k)} folder(s) | {format_byte_size(total_bytes)}")
        if t.rowCount():
            t.selectRow(0)

    def _on_cluster_selected(self) -> None:
        t = self.tbl_files
        t.setSortingEnabled(False)
        t.setRowCount(0)
        rows = self.tbl_clusters.selectionModel().selectedRows()
        if not rows or self.current_assignment is None:
            t.setSortingEnabled(True)
            return
        a = self.current_assignment
        name = self.tbl_clusters.item(rows[0].row(), 0).text()
        files = a.clusters.get(name, [])
        t.setRowCount(len(files))
        for row, fp in enumerate(files):
            shown = display_path(fp)
            item = text_item(Path(fp).name)
            item.setData(Qt.UserRole, shown)
            item.setToolTip(shown)
            t.setItem(row, 0, item)
            size = self._size_cache.get(str(fp), 0)
            t.setItem(row, 1, NumericTableItem(format_byte_size(size), size))
            fit = a.fit_at(name, row)
            if fit is None:  # Unknown (no distances): sorts last, after every known value.
                t.setItem(row, 2, NumericTableItem("—", 2.0))
                t.setItem(row, 3, text_item("—"))
            else:
                conf = NumericTableItem(f"{fit.confidence * 100:.1f} %", fit.confidence)
                conf.setToolTip("0 % means exactly halfway between this folder and the closest other one.")
                t.setItem(row, 2, conf)
                t.setItem(row, 3, text_item(fit.runner_up))
        t.setSortingEnabled(True)
        t.sortItems(2, Qt.AscendingOrder)  # The files that could belong to another folder first.
        self._filter_files()

    def _filter_files(self, *_args) -> None:
        needle = self.txt_file_search.text().strip().lower()
        t = self.tbl_files
        for row in range(t.rowCount()):
            item = t.item(row, 0)
            t.setRowHidden(row, bool(needle) and needle not in item.text().lower())

    def _play_file(self, row: int, _col: int = 0) -> None:
        path = self.tbl_files.item(row, 0).data(Qt.UserRole)
        if not path or not Path(path).is_file():
            self.show_error("File Not Found", f"The file does not exist (it may have been moved):\n{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _open_cluster_folder(self, row: int, _col: int) -> None:
        if self.last_run_dir is None or self.preview_assignment is not None:
            self.show_info("Cluster Folder", "This folder was not written to disk (Dry-Run).")
            return
        folder = self.last_run_dir / self.tbl_clusters.item(row, 0).text()
        self.open_path(str(folder if folder.is_dir() else self.last_run_dir))

    def _open_issue_folder(self, row: int, _col: int) -> None:
        item = self.tbl_issues.item(row, 1)
        if item is not None:
            self.open_path(str(Path(item.text()).parent))

    # ==================================================================
    # RESULTS: PROBLEM TRACKS
    # ==================================================================
    def _issue_passes(self, issue: Issue) -> bool:
        f = self.cmb_issue_filter.currentText()
        if f == "Collisions" and issue.kind != "Collision":
            return False
        if f == "Skipped" and not issue.kind.startswith("Skipped"):
            return False
        if f == "Failed" and not issue.kind.startswith("Failed"):
            return False
        if f == "Silent" and issue.kind != "Silent":
            return False
        if f == "Not analyzed" and issue.kind != "Not analyzed":
            return False
        needle = self.txt_issue_search.text().strip().lower()
        return not needle or needle in issue.path.lower() or needle in issue.reason.lower()

    def visible_issues(self) -> list[Issue]:
        return [i for i in self.issues if self._issue_passes(i)]

    def _refresh_issue_table(self, *_args) -> None:
        t = self.tbl_issues
        t.setSortingEnabled(False)
        t.setRowCount(0)
        rows = self.visible_issues()
        t.setRowCount(len(rows))
        for r, issue in enumerate(rows):
            t.setItem(r, 0, text_item(issue.kind))
            t.setItem(r, 1, text_item(issue.path))
            t.setItem(r, 2, text_item(issue.reason))
        t.setSortingEnabled(True)
        self.lbl_issue_count.setText(f"{format_int(len(rows))} of {format_int(len(self.issues))} problem(s)")
        self.results_tabs.setTabText(2, f"Problem Files ({format_int(len(self.issues))})")

    # ==================================================================
    # EXPORTS
    # ==================================================================
    def _ask_save_path(self, title: str, default_name: str, filt: str) -> Path | None:
        base = self.txt_output.text() or str(Path.home())
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path(base) / default_name), filt)
        return Path(path) if path else None

    def export_log(self, path: Path | None = None) -> Path | None:
        path = path or self._ask_save_path("Export Activity Log",
                                           f"activity_log_{datetime.now():%Y%m%d_%H%M%S}.txt", "Text Files (*.txt)")
        if not path:
            return None
        try:
            Path(path).write_text(self.log_view.plain_text() + "\n", encoding="utf-8")
        except OSError as ex:
            self.show_error("Export Failed", str(ex))
            return None
        self.log("ok", f"[EXPORT] Activity log saved: {path}")
        return Path(path)

    def export_cluster_csv(self, path: Path | None = None) -> Path | None:
        a = self.current_assignment
        if a is None:
            self.show_error("No Results", "There are no folder results to export yet.")
            return None
        path = path or self._ask_save_path("Export Cluster Results", f"clusters_K{a.k:02d}.csv", "CSV Files (*.csv)")
        if not path:
            return None
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Cluster", "File Name", "Size (Bytes)", "Size", "Confidence (%)", "Closest Other Folder",
                            "Path"])
                for name in sorted(a.clusters):
                    for index, fp in enumerate(a.clusters[name]):
                        try:
                            b = Path(fp).stat().st_size
                        except OSError:
                            b = 0
                        fit = a.fit_at(name, index)
                        w.writerow([name, Path(fp).name, b, format_byte_size(b),
                                    "" if fit is None else f"{fit.confidence * 100:.1f}",
                                    "" if fit is None else fit.runner_up, display_path(fp)])
        except OSError as ex:
            self.show_error("Export Failed", str(ex))
            return None
        self.log("ok", f"[EXPORT] Folder results saved ({format_int(a.total_files)} rows): {path}")
        return Path(path)

    def export_issues(self, path: Path | None = None) -> Path | None:
        rows = self.visible_issues()
        if not rows:
            self.show_info("Export Problem Files", "There are no failed, silent, skipped or colliding files.")
            return None
        path = path or self._ask_save_path("Export Problem Files", f"problem_tracks_{datetime.now():%Y%m%d_%H%M%S}.csv",
                                           "CSV Files (*.csv);;Text Files (*.txt)")
        if not path:
            return None
        try:
            path = Path(path)
            if path.suffix.lower() == ".csv":
                with path.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["Kind", "File", "Reason"])
                    for i in rows:
                        w.writerow([i.kind, i.path, i.reason])
            else:
                path.write_text("\n".join(f"[{i.kind}] {i.path} | {i.reason}" for i in rows) + "\n",
                                encoding="utf-8")
        except OSError as ex:
            self.show_error("Export Failed", str(ex))
            return None
        self.log("ok", f"[EXPORT] {format_int(len(rows))} problem file(s) saved: {path}")
        return path

    # ==================================================================
    # DATABASE MENU
    # ==================================================================
    def _db_ready(self) -> AppSettings | None:
        if self._block_if_busy():
            return None
        s = copy.deepcopy(self.collect_settings())
        if not s.effective_cache_db_path.is_file():
            self.show_error("No Database", f"The database does not exist yet:\n{s.effective_cache_db_path}")
            return None
        return s

    def view_cache_stats(self) -> None:
        s = self.preflight(need_output=False, retry=self.view_cache_stats)
        if s is None:
            return
        self._pipeline_active = False
        self.start_task(TaskRequest("stats", s), self._after_stats)

    def _after_stats(self, result: TaskResult) -> None:
        self._absorb_result(result)
        self._run_success = True
        st = result.stats
        if not st:
            return
        msg = (f"Database file       : {st['db_path']}\n"
               f"Database size       : {format_byte_size(st['db_size'])}\n"
               f"Configuration file  : {st['config_path']}\n"
               f"File identification : {st['key_mode']}\n"
               f"Fingerprints stored : {format_int(st['db_rows'])}\n"
               f"Files in folder     : {format_int(st['files_in_folder'])}\n"
               f"Unique files        : {format_int(st['unique_tracks'])}\n"
               f"Key collisions      : {format_int(st['collision_groups'])} group(s), "
               f"{format_int(st['skipped_collisions'])} skipped\n"
               f"Already analyzed    : {format_int(st['ready'])}\n"
               f"Pending analysis    : {format_int(st['pending'])}\n"
               f"Not in this folder  : {format_int(st['orphans'])}")
        for line in msg.splitlines():
            self.log("info", "    " + line)
        self._next_step = lambda: self._show_text_box("Database Statistics", "Analysis progress:", msg)

    def _show_text_box(self, title: str, text: str, details: str) -> None:
        box = QMessageBox(QMessageBox.Information, title, text, parent=self)
        box.setInformativeText(f"<pre>{details}</pre>")
        box.exec()

    def verify_db_integrity(self) -> None:
        s = self._db_ready()
        if s is None:
            return
        db = s.effective_cache_db_path
        self.log("info", f"[DATABASE] Checking integrity: {db}")

        def done(messages):
            self._run_success = True
            if messages == ["ok"]:
                self.log("ok", "[DATABASE] Integrity check passed.")
                self._next_step = lambda: self.show_info("Database Integrity",
                                                         "The integrity check passed:\nthe database is healthy.")
            else:
                for m in messages:
                    self.log("error", f"[DATABASE] {m}")
                self._next_step = lambda: QMessageBox.warning(
                    self, "Database Integrity", f"The integrity check reported {format_int(len(messages))} "
                                               "problem(s).\nSee the activity log for details.")
        self.start_job(lambda ctx: cache_db.integrity_check(db), done, "db", "Checking database integrity...")

    def backup_db_now(self) -> None:
        s = self._db_ready()
        if s is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Backup Folder", str(s.effective_backup_folder))
        if not folder:
            return

        def done(path):
            self._run_success = True
            self._on_backup_created(str(path))
            self.log("ok", f"[BACKUP] Backup created ({format_byte_size(Path(path).stat().st_size)}): {path}")
            self._next_step = lambda: self.show_info("Backup Created", f"The backup was created:\n{path}")
        self.start_job(lambda ctx: cache_db.backup_database(s.effective_cache_db_path, Path(folder),
                                                            s.backup_max_keep, tag="manual"),
                       done, "db", "Backing up the database...")

    def restore_db_from_backup(self) -> None:
        if self._block_if_busy():
            return
        s = copy.deepcopy(self.collect_settings())
        path, _ = QFileDialog.getOpenFileName(self, "Select Backup to Restore", str(s.effective_backup_folder),
                                              "SQLite Database (*.db);;All Files (*)")
        if not path:
            return
        db = s.effective_cache_db_path
        if not self.ask_yes_no("Restore Database", f"The current database will be OVERWRITTEN:\n{db}\n\n"
                                                   f"with this backup:\n{path}\n\nContinue?"):
            return
        self.db_guard.release()

        def done(_):
            self._run_success = True
            self.log("ok", f"[RESTORE] Database restored from: {path}")
            self._next_step = lambda: self.show_info("Restore Complete", "The database was restored.")
        self.start_job(lambda ctx: cache_db.restore_database(Path(path), db), done, "db", "Restoring the database...")

    def vacuum_db(self) -> None:
        s = self._db_ready()
        if s is None:
            return

        def done(sizes):
            self._run_success = True
            before, after = sizes
            self.log("ok", f"[DATABASE] Compacted: {format_byte_size(before)} -> {format_byte_size(after)}")
            self._next_step = lambda: self.show_info("Compact Database", f"The database was compacted.\n\n"
                                                                         f"Before: {format_byte_size(before)}\n"
                                                                         f"After: {format_byte_size(after)}")
        self.start_job(lambda ctx: cache_db.vacuum_database(s.effective_cache_db_path), done, "db",
                       "Compacting the database...")

    def prune_missing_tracks(self) -> None:
        s = self.preflight(need_output=False, retry=self.prune_missing_tracks)
        if s is None:
            return
        self._pipeline_active = False
        self.start_task(TaskRequest("prune_scan", s), lambda r: self._after_prune_scan(r, s))

    def _after_prune_scan(self, result: TaskResult, s: AppSettings) -> None:
        self._absorb_result(result)
        self._run_success = True
        orphans = result.orphan_keys
        if not orphans:
            self.log("ok", "[PRUNE] Every fingerprint belongs to a file in the input folder. Nothing to remove.")
            self._next_step = lambda: self.show_info("Prune Missing Files", "Nothing to remove:\nevery fingerprint "
                                                                             "belongs to a file in the input folder.")
            return
        self._next_step = lambda: self._confirm_and_prune(s, orphans)

    def _confirm_and_prune(self, s: AppSettings, orphans: list[str]) -> None:
        preview = "\n".join(orphans[:15]) + (f"\n... and {format_int(len(orphans) - 15)} more"
                                             if len(orphans) > 15 else "")
        if not self.ask_yes_no("Prune Missing Files",
                               f"{format_int(len(orphans))} fingerprint(s) do not match any file in the input "
                               f"folder and will be DELETED from the database:\n\n{preview}\n\nContinue?"):
            return
        if not self._make_pre_destructive_backup(s, "prune"):
            return
        conn = cache_db.open_cache_db(s.effective_cache_db_path)
        try:
            removed = cache_db.prune_keys(conn, orphans)
        finally:
            cache_db.close_cache_db(conn)
        self.log("ok", f"[PRUNE] Removed {format_int(removed)} fingerprint(s).")
        self.refresh_status_bar()

    def delete_reset_db(self) -> None:
        if self._block_if_busy():
            return
        s = copy.deepcopy(self.collect_settings())
        db, cfg = s.effective_cache_db_path, s.effective_cache_config_path
        if not db.exists() and not cfg.exists():
            self.show_info("Delete or Reset Database", "There is no database to delete.")
            return
        rows, size = cache_db.get_db_summary(db)
        choice = self.ask_choice(
            "Delete or Reset Database",
            f"This permanently deletes the database:\n{db}\n\nSize: {format_byte_size(size)}\n"
            f"Fingerprints lost: {format_int(rows)}\n\nFiles removed: .db, -wal, -shm and .config.json.",
            ["Back Up and Delete", "Delete Without Backup"], QMessageBox.Warning,
            default_index=0 if s.backup_before_destructive else -1)
        if choice < 0:
            return
        if choice == 0 and db.is_file():
            try:
                path = cache_db.backup_database(db, s.effective_backup_folder, s.backup_max_keep, tag="before_delete")
                self.log("ok", f"[BACKUP] Backup before deleting: {path}")
                self._on_backup_created(str(path))
            except Exception as ex:  # noqa: BLE001
                self.show_error("Backup Failed", f"The backup failed, so nothing was deleted:\n{ex}")
                return
        self.db_guard.release()
        try:
            deleted = cache_db.delete_cache_files(db, cfg)
        except OSError as ex:
            self.show_error("Delete Failed", f"The database could not be deleted (is it open elsewhere?):\n{ex}")
            self.db_guard.acquire(db)
            return
        for p in deleted:
            self.log("warn", f"[DATABASE] Deleted: {p}")
        self.log("ok", "[DATABASE] The database was reset.")
        self.refresh_status_bar()

    # ---------------- Idle auto-backup ----------------
    def _maybe_idle_backup(self) -> None:
        s = self.settings
        if self.is_busy or not s.backup_enabled or s.backup_interval_minutes <= 0:
            return
        if self._backup_thread is not None and self._backup_thread.is_alive():
            return
        db = s.effective_cache_db_path
        if not db.is_file():
            return
        last = self._last_backup_time
        changed_at = datetime.fromtimestamp(max((p.stat().st_mtime for p in cache_db.sidecar_paths(db) if p.exists()),
                                                default=0))
        if last is not None:
            due = (datetime.now() - last).total_seconds() >= s.backup_interval_minutes * 60
            if not due or changed_at <= last:
                return
        folder, keep = s.effective_backup_folder, s.backup_max_keep

        def run():
            try:
                path = cache_db.backup_database(db, folder, keep, tag="auto")
                self._backup_notifier.finished.emit(str(path), "")
            except Exception as ex:  # noqa: BLE001
                self._backup_notifier.finished.emit("", str(ex))
        self._backup_thread = threading.Thread(target=run, daemon=True, name="idle-backup")
        self._backup_thread.start()

    def _on_idle_backup_finished(self, path: str, error: str) -> None:
        if error:
            self.log("error", f"[BACKUP] Automatic backup failed: {error}")
        else:
            self.log("ok", f"[BACKUP] Automatic backup created: {path}")
            self._on_backup_created(path)

    # ==================================================================
    # SETTINGS / HELP
    # ==================================================================
    def restore_default_settings(self) -> None:
        if self._block_if_busy():
            return
        if not self.ask_yes_no("Restore Default Settings",
                               "Reset every preference to its default value?\n\nThese are kept: the theme, the input "
                               "and output folders, the recent input folders and the window layout."):
            return
        old = self.collect_settings()
        fresh = AppSettings(theme=old.theme, input_dir=old.input_dir, output_dir=old.output_dir,
                            recent_input_dirs=list(old.recent_input_dirs), window_geometry=old.window_geometry,
                            window_state=old.window_state, splitter_state=old.splitter_state,
                            results_splitter_state=old.results_splitter_state)
        self.settings = fresh
        self._apply_settings_to_ui()
        self._apply_tray_visibility()
        self.save_settings_now()
        self.log("ok", "[SETTINGS] Default settings restored (theme and folders kept).")

    def check_dependencies(self) -> None:
        s = self.collect_settings().resolved()
        lines = []
        ffmpeg = detect_ffmpeg(s.ffmpeg_path)
        lines.append(f"FFmpeg: {'OK - ' + ffmpeg if ffmpeg else 'NOT FOUND'}")
        if ffmpeg:
            lines.append(f"  {ffmpeg_version(ffmpeg)}")
        onnx = find_onnx_model()
        meta = read_onnx_metadata(onnx) if onnx else {}
        lines.append("")
        lines.append(f"ONNX model: {onnx if onnx else 'NOT FOUND (TensorFlow will be used)'}")
        if meta:
            lines.append(f"  Converted from: {meta.get('source_model_id', '?')} (TensorFlow "
                         f"{meta.get('tensorflow_version', '?')}, {meta.get('created', '?')})")
            lines.append(f"  Verified against TensorFlow: cosine similarity {meta.get('min_cosine', '?')} | "
                         f"largest relative difference {meta.get('max_rel_diff', meta.get('max_abs_diff', '?'))}")
        lines.append("")
        for mod, dist in (("PySide6", "PySide6"), ("onnxruntime", "onnxruntime"), ("numpy", "numpy"),
                          ("sklearn", "scikit-learn"), ("soundfile", "soundfile"), ("soxr", "soxr"),
                          ("tensorflow", "tensorflow"), ("kagglehub", "kagglehub")):
            found = module_available(mod)
            ver = package_version(dist, mod) or "?"
            optional = " (optional)" if mod in ("tensorflow", "kagglehub") and onnx else ""
            lines.append(f"{dist:<14} {'OK  ' + ver if found else 'MISSING'}{optional}")
        for line in lines:
            if line:
                level = "warn" if ("MISSING" in line and "optional" not in line) or "NOT FOUND" in line else "info"
                self.log(level, f"[CHECK] {line}")
        self._show_text_box("FFmpeg and Dependencies", "Environment check:", "\n".join(lines))

    def show_about(self) -> None:
        AboutDialog(self.app_icon, self).exec()

    # ==================================================================
    # TRAY, WINDOW STATE AND SAFE SHUTDOWN
    # ==================================================================
    def showEvent(self, event):
        super().showEvent(event)
        set_dark_title_bar(int(self.winId()), self.is_dark)
        if not self._min_width_applied:
            QTimer.singleShot(0, self._apply_minimum_width)

    def _apply_minimum_width(self) -> None:
        """Minimum width that keeps the first seven toolbar buttons (through Pause and Cancel) visible."""
        self._min_width_applied = True
        button = self.toolbar.widgetForAction(self.tb_actions["cancel"])
        if button is None:
            return
        needed = button.geometry().right() + 18 + self.toolbar.geometry().left() + 12
        self.setMinimumWidth(max(self.minimumSizeHint().width(), needed))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:
            if self.isMinimized():
                self._restore_maximized = bool(event.oldState() & Qt.WindowMaximized)
                if self.act_tray.isChecked() and self.tray.isVisible():
                    QTimer.singleShot(0, self.hide)
        elif event.type() == QEvent.ActivationChange and self.isActiveWindow() and not self.is_busy:
            self.taskbar.set_state(int(self.winId()), "none")

    def _on_tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.DoubleClick:
            self.toggle_window_from_tray()

    def _update_tray_menu(self) -> None:
        self.tray_act_toggle.setText("Hide Window" if self.isVisible() and not self.isMinimized() else "Show Window")

    def toggle_window_from_tray(self) -> None:
        if self.isVisible() and not self.isMinimized():
            self._restore_maximized = self.isMaximized()
            self.hide()
        else:
            self.restore_from_tray()

    def restore_from_tray(self) -> None:
        if self._restore_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def show_from_tray(self) -> None:  # Backwards-compatible name.
        self.restore_from_tray()

    def _exit_from_tray(self) -> None:
        if self.isHidden() or self.isMinimized():
            self.restore_from_tray()
        self.close()

    def request_signal_close(self) -> None:
        """Called on SIGINT/SIGTERM: performs the same safe shutdown without asking."""
        self.log("warn", "[SIGNAL] Termination signal received. Shutting down safely...")
        self._signal_close = True
        self.close()

    def confirm_stop_and_exit(self, progress_text: str) -> bool:
        msg = (f"A task is running ({progress_text}).\n\nDo you want to stop it safely, save all progress to the "
               "database, and exit?")
        box = QMessageBox(QMessageBox.Warning, "Task Running", msg, parent=self)
        stop = box.addButton("Stop, Save and Exit", QMessageBox.DestructiveRole)
        cont = box.addButton("Continue Running", QMessageBox.RejectRole)
        box.setDefaultButton(cont)
        box.exec()
        return box.clickedButton() is stop

    def _progress_description(self) -> str:
        done, total, phase = self.current_progress
        if total > 0:
            return f"e.g., {phase} {format_int(done)} / {format_int(total)}"
        return f"e.g., {phase or self.lbl_state.text()}"

    def closeEvent(self, event):
        if self._force_quit:
            event.accept()
            return
        if self.is_busy:
            event.ignore()  # Never close while a worker is running.
            if self._shutting_down:
                return
            if not self._signal_close and not self.confirm_stop_and_exit(self._progress_description()):
                return
            self._shutting_down = True
            self._exit_after_task = True
            self._next_step = None
            self._pipeline_active = False
            if self.isHidden():
                self.restore_from_tray()
            self.centralWidget().setEnabled(False)
            self.menuBar().setEnabled(False)
            self.toolbar.setEnabled(False)
            self.set_state("Shutting down safely, saving progress...")
            self.log("warn", "[SHUTDOWN] Waiting for the current file to finish, then saving progress...")
            if self.worker is not None:
                self.worker.control.stop()
            return
        if self.settings.confirm_exit_idle and not self._signal_close:
            if not self.ask_yes_no("Exit", f"Exit {APP_NAME}?", default_no=False):
                event.ignore()
                return
        self._final_cleanup()
        event.accept()
        QTimer.singleShot(0, QApplication.quit)  # quitOnLastWindowClosed is off (tray support).

    def _final_cleanup(self) -> None:
        self.save_settings_now()
        if self._backup_thread is not None and self._backup_thread.is_alive():
            self._backup_thread.join(timeout=30)
        set_prevent_sleep(False)
        self.taskbar.set_state(int(self.winId()), "none")
        self.taskbar.close()
        self.db_guard.release()
        self.tray.hide()

    def _finish_safe_shutdown(self) -> None:
        """Runs after the worker stopped cleanly: its database connection was committed, checkpointed and closed."""
        self.log("ok", "[SHUTDOWN] Progress saved. Exiting.")
        self._final_cleanup()
        self._force_quit = True
        self.close()
        QApplication.quit()
