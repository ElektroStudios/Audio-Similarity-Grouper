"""User interface construction (actions, menus, toolbar, tabs, status bar and tray) for the main window."""

from __future__ import annotations


from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGridLayout,
                               QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMenu,
                               QPushButton, QRadioButton, QScrollArea, QSpinBox, QSplitter,
                               QSystemTrayIcon, QTableWidget, QTabWidget, QToolBar, QVBoxLayout, QWidget)

from ..formatting import sentence_lines
from ..naming import KEY_MODE_LABELS
from ..settings import (AUTOK_ENGINE_LABELS, DB_COLLISION_LABELS, EXTENSION_DESCRIPTIONS, FFMPEG_EXTENSIONS,
                        INFERENCE_ENGINE_LABELS, NORMALIZATION_LABELS, OUTPUT_COLLISION_LABELS, OUTPUT_MODE_LABELS,
                        OUTPUT_MODES, STANDARD_EXTENSIONS, WHEN_FINISHED, WHEN_FINISHED_LABELS)
from .icons import ICONS
from .widgets import ElidedLabel, FolderLineEdit, FolderNameValidator, LogView, SilhouetteBarDelegate, StateProgressBar

SPIN_WIDTH = 150
NORMALIZATION_HELP = {
    "standard": ("Rescales each of the 1,024 YAMNet dimensions to an average of 0 and a spread of 1. "
                 "Good general separation, but a few silent or noisy files can distort the distances."),
    "l2": ("Scales every file's fingerprint to the same length, so files are compared by the 'direction' of "
           "their sound (cosine similarity). Recommended for neural audio fingerprints: silent or unusual "
           "files cannot skew the folders or the Auto-K scores."),
}
ENGINE_HELP = {
    "minibatch": ("Mini-Batch K-Means trains on random batches of files: much faster, with a small "
                  "approximation. Uses the Batch Size below."),
    "full": ("Full K-Means uses every file in every step, exactly like the final grouping: slower, but the "
             "ranking of folder counts is more reliable. Uses the number of initializations below."),
}
ISSUE_FILTERS = ["All Problems", "Collisions", "Skipped", "Failed", "Silent", "Not analyzed"]


def help_label(text: str) -> QLabel:
    """
    Muted help text, one sentence per line when it is long (no word-wrap: Qt's word-wrapped labels leave
    height gaps inside form layouts, and width-based wrapping would split sentences).
    """
    label = QLabel(sentence_lines(text))
    label.setObjectName("helpText")
    label.setWordWrap(False)
    return label


def tensorflow_available() -> bool:
    from ..audio import module_available
    return module_available("tensorflow")


def warning_banner(text: str) -> QFrame:
    """Warning box: the icon and the text are separate labels, so every line of text stays aligned."""
    frame = QFrame()
    frame.setObjectName("warningBanner")
    row = QHBoxLayout(frame)
    row.setContentsMargins(9, 7, 9, 7)
    row.setSpacing(8)
    icon = QLabel("⚠")
    icon.setAlignment(Qt.AlignTop | Qt.AlignLeft)
    label = QLabel(sentence_lines(text))
    label.setObjectName("warningBannerText")
    row.addWidget(icon, 0, Qt.AlignTop)
    row.addWidget(label, 1)
    return frame


EXTENSION_COLUMNS = 8
AUTOK_COLUMN_TIPS = (
    "Position in the ranking (1 = the clearest separation).",
    "Number of output folders evaluated. Double-click the row to use it.",
    "Silhouette score: how clearly the files are separated, from -1 to +1. Higher is better.",
    "Silhouette score as a bar, relative to the best one.",
    "Inertia: how far the files are from the center of their folder. It always decreases as the number of "
    "folders grows, so it is only useful to find the elbow point.",
    "Seconds needed to evaluate this number of folders.",
    "BEST: highest Silhouette score. ELBOW: point where adding more folders stops paying off.",
)
COLORED_BUTTONS = ("primaryButton", "pauseButton", "resumeButton", "cancelButton")


def icon_for(widget, name: str):
    """Theme icon, or a white one for push buttons with a colored background (All-in-One, Pause, Cancel)."""
    if widget.objectName() in COLORED_BUTTONS:
        return ICONS.on_colored_button(name)
    if isinstance(widget, QAction) and widget.isCheckable():
        return ICONS.get(name, checked=widget.isChecked())
    return ICONS.get(name)


class UiBuilderMixin:
    """Builds every widget of MainWindow. Behaviour lives in main_window.MainWindow."""

    # ==================================================================
    # ACTIONS
    # ==================================================================
    AUDIO_SUMMARY_TIP = ("Analysis settings that shape every fingerprint (Advanced tab).\n"
                         "Changing any of them, except the feature normalization, requires resetting the database.")

    def _action(self, text, slot=None, shortcut=None, tip="", icon=None, checkable=False) -> QAction:
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
            act.setShortcutContext(Qt.WindowShortcut)
        if tip:
            act.setToolTip(tip)
            act.setStatusTip(tip)
        act.setCheckable(checkable)
        if icon:
            act.setIcon(ICONS.get(icon))
            act.setProperty("iconName", icon)
            if checkable:  # The icon shows the checked state (badge); Qt draws no check mark next to icons.
                act.toggled.connect(lambda checked, a=act: a.setIcon(icon_for(a, a.property("iconName"))))
        if slot is not None:
            act.triggered.connect(slot)
        return act

    def _build_actions(self) -> None:
        a = self._action
        # File
        self.act_select_input = a("&Select Input Folder...", self.browse_input_dir, "Ctrl+O",
                                  "Choose the folder with the music to analyze and group.", "input_folder")
        self.act_select_output = a("Select O&utput Folder...", self.browse_output_dir, "Ctrl+Shift+O",
                                   "Choose the folder where the cluster folders or playlists are created.",
                                   "output_folder")
        self.act_open_input = a("Open I&nput Folder in Explorer", self.open_input_in_explorer, "Ctrl+Shift+E",
                                "Show the input folder in the system file manager.", "open_external")
        self.act_open_output = a("Open Output Folder in &Explorer", self.open_output_in_explorer, "Ctrl+E",
                                 "Show the output folder (or the last created cluster folder) in the system "
                                 "file manager.", "open_external")
        self.act_export_log = a("Export Activity &Log...", self.export_log, "Ctrl+S",
                                "Save the complete activity log to a text file.", "log")
        self.act_export_clusters = a("Export &Cluster Results (CSV)...", self.export_cluster_csv, "Ctrl+Shift+S",
                                     "Save the current folder assignment (folder, file, size, path) to a CSV file.",
                                     "table")
        self.act_export_issues = a("Export &Problem Files...", self.export_issues, "Ctrl+Alt+S",
                                   "Save the failed, silent, skipped and colliding files to a .txt or .csv file.",
                                   "export")
        self.act_exit = a("E&xit", self.close, "Ctrl+Q", "Exit the application safely.", "exit")
        # Database
        self.act_db_select = a("&Select Database File...", self.select_cache_db, "Ctrl+Shift+D",
                               "Choose which fingerprint database file to use.", "database")
        self.act_db_stats = a("&View Statistics", self.view_cache_stats, "F5",
                              "Scan the input folder and show how many files are analyzed and how many are pending.",
                              "stats")
        self.act_db_verify = a("Verify &Integrity", self.verify_db_integrity, "Ctrl+Shift+I",
                               "Check the database file for corruption ('PRAGMA integrity_check').", "integrity")
        self.act_db_vacuum = a("&Compact Database", self.vacuum_db, "Ctrl+Shift+K",
                               "Reclaim unused disk space ('PRAGMA wal_checkpoint(TRUNCATE)' and 'VACUUM').",
                               "compact")
        self.act_db_prune = a("&Prune Missing Files...", self.prune_missing_tracks, "Ctrl+Shift+P",
                              "Remove fingerprints of files that no longer exist in the input folder.", "prune")
        self.act_db_backup = a("&Back Up Now...", self.backup_db_now, "Ctrl+B",
                               "Create a consistent copy of the database while it is in use (SQLite backup API).",
                               "backup")
        self.act_db_restore = a("&Restore from Backup...", self.restore_db_from_backup, "Ctrl+Shift+B",
                                "Replace the current database with a previous backup.", "restore")
        self.act_db_open_folder = a("&Open Database Folder in Explorer", self.open_cache_folder, "Ctrl+Shift+F",
                                    "Show the folder that contains the database file.", "open_external")
        self.act_db_delete = a("&Delete or Reset Database...", self.delete_reset_db, "Ctrl+Shift+Del",
                               "Delete the database (.db, -wal, -shm and .config.json). Every fingerprint is lost.",
                               "delete_database")
        # Actions
        self.act_all = a("&All-in-One (Analyze and Group)", self.run_all_in_one, "Ctrl+R",
                         "Analyze the pending files, then group them using the selected output mode.", "all_in_one")
        self.act_analyze = a("Step &1: Analyze Files", self.run_analyze_only, "Ctrl+1",
                             "Extract acoustic fingerprints of the files that are not analyzed yet.\n"
                             "No files are copied or moved.", "analyze")
        self.act_group = a("Step &2: Group Files", self.run_group_only, "Ctrl+2",
                           "Group the analyzed files into folders using the selected output mode.\n"
                           "No new files are analyzed.", "group")
        self.act_preview = a("Pre&view Groups (Dry-Run)", self.run_preview, "Ctrl+3",
                             "Group the analyzed files and show the result without writing anything to disk.",
                             "preview")
        self.act_autok = a("&Find the Best Number of Folders (Auto-K)", self.run_autok_now, "Ctrl+K",
                           "Evaluate the Auto-K range and rank each number of folders by its Silhouette score.\n"
                           "Nothing is written to disk.", "autok")
        self.act_pause = a("&Pause", self.toggle_pause, "Ctrl+P",
                           "Pause or resume the running task (the file being processed always finishes first).",
                           "pause")
        self.act_cancel = a("&Cancel Current Task", self.cancel_task, "Esc",
                            "Stop the running task safely. All progress is saved to the database.", "cancel")
        # View
        self.theme_group = QActionGroup(self)
        self.act_theme = {}
        for name, accel in (("System", "&System"), ("Dark", "&Dark"), ("Light", "&Light")):
            act = a(accel, lambda checked=False, n=name: self.set_theme(n), None, f"Use the {name} theme.",
                    checkable=True)
            self.theme_group.addAction(act)
            self.act_theme[name] = act
        self.act_show_log = a("Show Activity &Log", self._on_menu_show_log, "Ctrl+Shift+L",
                              "Show or hide the activity log panel.", "log", checkable=True)
        self.act_auto_scroll = a("&Auto-Scroll Activity Log", self._on_menu_autoscroll, "Ctrl+Alt+A",
                                 "Keep the newest log line visible.", "autoscroll", checkable=True)
        self.act_clear_log = a("&Clear Activity Log", lambda: self.log_view.clear(), "Ctrl+L",
                               "Remove every line from the activity log.", "clear")
        self.act_show_tray = a("Show System Tra&y Icon", self._on_menu_show_tray, "Ctrl+Alt+T",
                               "Show the application icon in the notification area (system tray).", "tray",
                               checkable=True)
        self.act_tray = a("&Minimize to System Tray", self._on_menu_tray, "Ctrl+Alt+M",
                          "Hide the window in the system tray when it is minimized.\n"
                          "Requires the system tray icon to be shown.", "minimize_tray", checkable=True)
        self.act_reset_layout = a("&Reset Window Layout", self.reset_layout, "Ctrl+Alt+R",
                                  "Restore the default window size and panel positions.", "layout")
        # Settings / Help
        self.act_restore_defaults = a("&Restore Default Settings...", self.restore_default_settings, "Ctrl+Alt+D",
                                      "Reset every preference to its default value (the theme is kept).", "restore")
        self.act_about = a("&About", self.show_about, None, "Information about this application.", "about")
        self.act_check_deps = a("&Check FFmpeg and Dependencies", self.check_dependencies, None,
                                "Show the FFmpeg status and the installed version of every required library.",
                                "checklist")

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(self.act_select_input)
        self.menu_recent = m.addMenu(ICONS.get("recent"), "&Recent Input Folders")
        self.menu_recent.aboutToShow.connect(self._rebuild_recent_menu)
        m.addAction(self.act_select_output)
        m.addSeparator()
        m.addAction(self.act_open_input)
        m.addAction(self.act_open_output)
        m.addSeparator()
        m.addAction(self.act_export_log)
        m.addAction(self.act_export_clusters)
        m.addAction(self.act_export_issues)
        m.addSeparator()
        m.addAction(self.act_exit)

        m = mb.addMenu("&Database")
        m.addAction(self.act_db_select)
        m.addSeparator()
        m.addAction(self.act_db_stats)
        m.addSeparator()
        for act in (self.act_db_verify, self.act_db_vacuum, self.act_db_prune):
            m.addAction(act)
        m.addSeparator()
        m.addAction(self.act_db_backup)
        m.addAction(self.act_db_restore)
        m.addSeparator()
        m.addAction(self.act_db_open_folder)
        m.addSeparator()
        m.addAction(self.act_db_delete)

        m = mb.addMenu("&Actions")
        m.addAction(self.act_all)
        m.addSeparator()
        m.addAction(self.act_analyze)
        m.addAction(self.act_group)
        m.addSeparator()
        m.addAction(self.act_preview)
        m.addAction(self.act_autok)
        m.addSeparator()
        m.addAction(self.act_pause)
        m.addAction(self.act_cancel)

        m = mb.addMenu("&View")
        tm = self.menu_theme = m.addMenu(ICONS.get("theme"), "&Theme")
        for act in self.act_theme.values():
            tm.addAction(act)
        m.addSeparator()
        m.addAction(self.act_show_log)
        m.addAction(self.act_clear_log)
        m.addAction(self.act_auto_scroll)
        m.addSeparator()
        m.addAction(self.act_show_tray)
        m.addAction(self.act_tray)
        m.addSeparator()
        m.addAction(self.act_reset_layout)

        m = mb.addMenu("&Settings")
        m.addAction(self.act_restore_defaults)

        m = mb.addMenu("&Help")
        m.addAction(self.act_about)
        m.addSeparator()
        m.addAction(self.act_check_deps)
        for menu in mb.findChildren(QMenu):
            menu.setToolTipsVisible(True)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main Toolbar", self)
        tb.setObjectName("mainToolbar")
        tb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        tb.setIconSize(QSize(28, 28))
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(tb)
        self.toolbar = tb
        self.tb_actions = {}
        for key, act, label in (
            ("input", self.act_select_input, "Select Input Folder"), ("analyze", self.act_analyze, "Analyze Files"),
            ("autok", self.act_autok, "Best Folder Count"), ("preview", self.act_preview, "Preview"),
            ("group", self.act_group, "Group Files"), (None, None, None),
            ("pause", self.act_pause, "Pause"), ("cancel", self.act_cancel, "Cancel"), (None, None, None),
            ("output", self.act_open_output, "Open Output Folder"),
            ("delete", self.act_db_delete, "Delete Database"),
        ):
            if act is None:
                tb.addSeparator()
                continue
            proxy = QAction(act.icon(), label, self)
            proxy.setToolTip(act.toolTip())
            proxy.setProperty("iconName", act.property("iconName"))
            proxy.triggered.connect(act.trigger)
            tb.addAction(proxy)
            self.tb_actions[key] = proxy

    # ==================================================================
    # HELPERS
    # ==================================================================
    @staticmethod
    def _set_icon(widget, name: str) -> None:
        """Sets a theme-aware icon (re-drawn automatically when the theme changes)."""
        widget.setIcon(icon_for(widget, name))
        widget.setProperty("iconName", name)

    @staticmethod
    def _spin(minimum: int, maximum: int, tip: str, suffix: str = "", special: str = "") -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(minimum, maximum)
        sp.setGroupSeparatorShown(True)  # Thousands separators (e.g. 5,000).
        sp.setAccelerated(True)
        sp.setToolTip(tip)
        sp.setFixedWidth(SPIN_WIDTH)
        if suffix:
            sp.setSuffix(suffix)
        if special:
            sp.setSpecialValueText(special)
        return sp

    @staticmethod
    def _tip(widget, tip: str):
        widget.setToolTip(tip)
        return widget

    @staticmethod
    def _form(group: QGroupBox) -> QFormLayout:
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        return form

    @staticmethod
    def _stack(*widgets) -> QWidget:
        """Vertical container (field widget + help text) usable as a single form field."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(3)
        for w in widgets:
            v.addWidget(w, 0, Qt.AlignLeft) if isinstance(w, (QSpinBox, QLabel)) else v.addWidget(w)
        return box

    @staticmethod
    def _row(*widgets, stretch_last: bool = False) -> QWidget:
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        for i, w in enumerate(widgets):
            if isinstance(w, int):
                h.addSpacing(w)
            else:
                h.addWidget(w, 1 if (stretch_last and i == len(widgets) - 1) else 0)
        if not stretch_last:
            h.addStretch(1)
        return box

    @staticmethod
    def _align_form_labels(container: QWidget) -> None:
        """Gives every form label in the container the same width, so all fields line up across groups."""
        labels = []
        for form in container.findChildren(QFormLayout):
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.LabelRole)
                if item is not None and isinstance(item.widget(), QLabel):
                    labels.append(item.widget())
        width = max((lbl.sizeHint().width() for lbl in labels), default=0)
        for lbl in labels:
            lbl.setMinimumWidth(width)

    @staticmethod
    def _scroll(content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(content)
        return area

    def _folder_row(self, tip: str, browse_slot, open_slot):
        edit = FolderLineEdit()
        edit.setToolTip(tip + "\nYou can also drag and drop a folder here.")
        edit.setPlaceholderText("Drag and drop a folder here, or click Browse...")
        browse = self._tip(QPushButton("Browse..."), "Choose the folder with a dialog.")
        self._set_icon(browse, "input_folder")
        browse.clicked.connect(browse_slot)
        open_btn = self._tip(QPushButton("Open in Explorer"), "Show this folder in the system file manager.")
        self._set_icon(open_btn, "open_external")
        open_btn.clicked.connect(open_slot)
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(browse)
        row.addWidget(open_btn)
        return edit, browse, open_btn, row

    # ==================================================================
    # CENTRAL AREA
    # ==================================================================
    def _build_central(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_main_tab(), "Main")
        self.tabs.addTab(self._build_results_tab(), "Results and Inspector")
        self.settings_content = self._build_settings_tab()
        self.tabs.addTab(self._scroll(self.settings_content), "Settings")
        self.advanced_content = self._build_advanced_tab()
        self.tabs.addTab(self._scroll(self.advanced_content), "Advanced")
        self.tabs.setTabToolTip(0, "Daily use: folders, number of folders, output mode and main actions.")
        self.tabs.setTabToolTip(1, "Auto-K ranking, cluster explorer and problem files.")
        self.tabs.setTabToolTip(2, "FFmpeg, file types, output folders, database and backups.")
        self.tabs.setTabToolTip(3, "Clustering engine, audio analysis model and performance.")

        self.log_view = LogView()
        self.log_view.saveRequested.connect(self.export_log)
        self.log_view.autoScrollChanged.connect(self._on_log_autoscroll)

        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setObjectName("mainSplitter")
        self.splitter.addWidget(self.tabs)
        self.splitter.addWidget(self.log_view)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

    # ---------------- Main ----------------
    def _build_main_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        config = QWidget()
        layout = QVBoxLayout(config)

        grp = QGroupBox("Folders")
        form = self._form(grp)
        self.txt_input, self.btn_browse_input, self.btn_open_input, row = self._folder_row(
            "Input folder: the music collection to analyze.\nAudio files are never renamed or modified.",
            self.browse_input_dir, self.open_input_in_explorer)
        self.txt_input.folderDropped.connect(self._on_input_folder_set)
        form.addRow("Input Folder:", row)
        self.chk_recursive = self._tip(QCheckBox("Include subfolders (recursive scan)"),
                                       "Also scan every subfolder of the input folder, not only its top level.")
        form.addRow("", self.chk_recursive)
        self.txt_output, self.btn_browse_output, self.btn_open_output, row = self._folder_row(
            "Output folder: where the 'Clusters_KXX' folders or the playlists are created.",
            self.browse_output_dir, self.open_output_in_explorer)
        self._set_icon(self.btn_browse_output, "output_folder")
        form.addRow("Output Folder:", row)
        layout.addWidget(grp)

        grp = QGroupBox("Number of Output Folders")
        grid = QGridLayout(grp)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(7)
        self.rb_fixed = self._tip(QRadioButton("Fixed number of folders:"),
                                  "Group the files into exactly this number of folders.")
        self.spin_k = self._spin(2, 100_000, "Number of folders to create (minimum 2).")
        self.rb_auto = self._tip(QRadioButton("Automatic (Auto-K): find the best number of folders in this range"),
                                 "Evaluate every number of folders between the minimum and the maximum (using the "
                                 "step) and pick the one whose files are separated most clearly (Silhouette score).")
        self.k_mode_group = QButtonGroup(self)
        self.k_mode_group.addButton(self.rb_fixed)
        self.k_mode_group.addButton(self.rb_auto)
        self.rb_fixed.toggled.connect(self._update_k_mode_enabled)
        self.spin_kmin = self._spin(2, 100_000, "Smallest number of folders to evaluate (minimum 2).")
        self.spin_kmax = self._spin(2, 100_000, "Largest number of folders to evaluate.")
        self.spin_kstep = self._spin(1, 10_000, "Distance between consecutive numbers of folders to evaluate.\n"
                                                "Example: minimum 10, maximum 20, step 5 evaluates 10, 15 and 20.")
        for sp in (self.spin_kmin, self.spin_kmax, self.spin_kstep):
            sp.valueChanged.connect(self._update_autok_preview)
        self.lbl_autok_candidates = QLabel()
        self.lbl_autok_candidates.setObjectName("helpText")
        self.chk_unattended = self._tip(QCheckBox("Unattended: apply the best number automatically, without asking"),
                                        "Checked: the best number of folders is applied and the output starts on "
                                        "its own.\nUnchecked: the ranking is shown and you confirm before any file "
                                        "is copied or moved.")
        self.btn_run_autok = self._tip(QPushButton("Run Auto-K Now"),
                                       "Evaluate the range now and show the ranking. Nothing is written to disk.")
        self._set_icon(self.btn_run_autok, "autok")
        self.btn_run_autok.clicked.connect(self.run_autok_now)
        grid.addWidget(self.rb_fixed, 0, 0, 1, 2)
        grid.addWidget(self.spin_k, 0, 2)
        grid.addWidget(self.rb_auto, 1, 0, 1, 4)
        for r, (text, sp) in enumerate((("Minimum folders:", self.spin_kmin), ("Maximum folders:", self.spin_kmax),
                                        ("Step:", self.spin_kstep)), start=2):
            grid.addWidget(QLabel(text), r, 1)
            grid.addWidget(sp, r, 2)
        grid.addWidget(self.lbl_autok_candidates, 5, 1, 1, 3)
        grid.addWidget(self.chk_unattended, 6, 1, 1, 3)
        grid.addWidget(self.btn_run_autok, 7, 1, 1, 2, Qt.AlignLeft)
        grid.setColumnMinimumWidth(0, 18)
        grid.setColumnStretch(3, 1)
        self.autok_widgets = (self.spin_kmin, self.spin_kmax, self.spin_kstep, self.chk_unattended)
        layout.addWidget(grp)

        grp = QGroupBox("Output")
        form = self._form(grp)
        self.cmb_output_mode = QComboBox()
        for key in OUTPUT_MODES:
            self.cmb_output_mode.addItem(OUTPUT_MODE_LABELS[key], key)
        self.cmb_output_mode.setToolTip(
            "Copy: safe, the original files are not touched.\nMove: the original files are moved (asks first).\n"
            "M3U8: writes one playlist per folder; no audio file is duplicated.\n"
            "Preview: fills 'Results and Inspector' without writing anything to disk.")
        form.addRow("Output Mode:", self.cmb_output_mode)
        self.cmb_when_finished = QComboBox()
        for key in WHEN_FINISHED:
            self.cmb_when_finished.addItem(WHEN_FINISHED_LABELS[key], key)
        self.cmb_when_finished.setToolTip("What to do after a long task finishes successfully.\n"
                                          "Sleep and shut down show a 60-second countdown that you can cancel.")
        form.addRow("When Finished:", self.cmb_when_finished)
        layout.addWidget(grp)
        layout.addStretch(1)
        self._align_form_labels(config)
        outer.addWidget(self._scroll(config), 1)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(9, 4, 9, 6)
        btns = QHBoxLayout()
        self.btn_all = self._tip(QPushButton("All-in-One"), self.act_all.toolTip())
        self.btn_all.setObjectName("primaryButton")
        self.btn_analyze = self._tip(QPushButton("Analyze Files"), self.act_analyze.toolTip())
        self.btn_group = self._tip(QPushButton("Group Files"), self.act_group.toolTip())
        self.btn_pause = self._tip(QPushButton("Pause"), self.act_pause.toolTip())
        self.btn_pause.setObjectName("pauseButton")
        self.btn_cancel = self._tip(QPushButton("Cancel"), self.act_cancel.toolTip())
        self.btn_cancel.setObjectName("cancelButton")
        for b, act in ((self.btn_all, self.act_all), (self.btn_analyze, self.act_analyze),
                       (self.btn_group, self.act_group), (self.btn_pause, self.act_pause),
                       (self.btn_cancel, self.act_cancel)):
            b.setMinimumHeight(34)
            self._set_icon(b, act.property("iconName"))
            b.clicked.connect(act.trigger)
            btns.addWidget(b)
        bottom_layout.addLayout(btns)

        grp = QGroupBox("Progress")
        v = QVBoxLayout(grp)
        self.lbl_phase = QLabel("Idle")
        self.lbl_phase.setObjectName("phaseLabel")
        self.lbl_phase.setToolTip("What the application is doing right now.")
        self.progress = StateProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setToolTip("Progress of the current step.\nBlue: running | Green: finished | "
                                 "Amber: paused or cancelled | Red: failed.")
        self.lbl_progress = QLabel("")
        self.lbl_progress.setToolTip("Processed / total, percentage, elapsed time and estimated time remaining.")
        v.addWidget(self.lbl_phase)
        v.addWidget(self.progress)
        v.addWidget(self.lbl_progress)
        bottom_layout.addWidget(grp)
        outer.addWidget(bottom, 0)
        return page

    # ---------------- Results ----------------
    def _make_table(self, headers: list[str], tip: str) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setAlternatingRowColors(True)
        t.setSortingEnabled(True)
        t.verticalHeader().setVisible(False)
        t.horizontalHeader().setSectionsClickable(True)
        t.horizontalHeader().setSortIndicatorShown(True)
        # The general help goes on the header, not on the whole table: a table-wide tooltip fights with the
        # cells' own tooltips (Qt hides it over cells without one and shows it again, so it flickers away).
        t.horizontalHeader().setToolTip(tip)
        return t

    def _build_results_tab(self) -> QWidget:
        self.results_tabs = QTabWidget()
        page = QWidget()
        v = QVBoxLayout(page)
        top = QHBoxLayout()
        self.lbl_autok_summary = QLabel("Run Auto-K to rank the possible numbers of folders.")
        self.cmb_autok_filter = QComboBox()
        self.cmb_autok_filter.addItem("Show All", "all")
        self.cmb_autok_filter.addItem("Top 10 Only", "top10")
        self.cmb_autok_filter.setToolTip("Show every evaluated number of folders, or only the 10 best.")
        self.cmb_autok_filter.currentIndexChanged.connect(self._apply_autok_filter)
        self.btn_apply_k = self._tip(QPushButton("Apply Selected K"),
                                     "Switch to 'Fixed number of folders' using the selected row "
                                     "(double-clicking a row does the same).")
        self.btn_apply_k.clicked.connect(self.apply_selected_k)
        top.addWidget(self.lbl_autok_summary, 1)
        top.addWidget(self.cmb_autok_filter)
        top.addWidget(self.btn_apply_k)
        v.addLayout(top)
        self.tbl_autok = self._make_table(
            ["Rank (#)", "Folders (K)", "Silhouette Score", "Visual Bar", "Inertia", "Time (s)", "Notes"],
            "Auto-K ranking. Click any column header to sort it (numeric order).\n"
            "Double-click a row to use that number of folders.")
        self.bar_delegate = SilhouetteBarDelegate(self.tbl_autok)
        self.tbl_autok.setItemDelegateForColumn(3, self.bar_delegate)
        self.tbl_autok.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_autok.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_autok.cellDoubleClicked.connect(lambda r, c: self.apply_selected_k())
        v.addWidget(self.tbl_autok)
        self.results_tabs.addTab(page, "Auto-K Ranking")

        page = QWidget()
        v = QVBoxLayout(page)
        top = QHBoxLayout()
        self.lbl_cluster_summary = QLabel("Run 'Group Files' or 'Preview' to explore the folders.")
        self.btn_execute_output = self._tip(QPushButton("Apply and Write Output Now"),
                                            "Write the previewed folders to disk (copy, move or playlists) "
                                            "keeping exactly the same assignment.")
        self.btn_execute_output.setEnabled(False)
        self.btn_execute_output.clicked.connect(self.execute_preview_output)
        top.addWidget(self.lbl_cluster_summary, 1)
        top.addWidget(self.btn_execute_output)
        v.addLayout(top)
        self.results_splitter = QSplitter(Qt.Horizontal)
        self.results_splitter.setObjectName("resultsSplitter")
        self.tbl_clusters = self._make_table(["Cluster", "Files", "Total Size"],
                                             "Folders with their number of files and total size.\n"
                                             "Double-click to open the folder (if it was written to disk).")
        self.tbl_clusters.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_clusters.itemSelectionChanged.connect(self._on_cluster_selected)
        self.tbl_clusters.cellDoubleClicked.connect(self._open_cluster_folder)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.txt_file_search = QLineEdit()
        self.txt_file_search.setPlaceholderText("Search files in the selected folder...")
        self.txt_file_search.setClearButtonEnabled(True)
        self.txt_file_search.setToolTip("Show only the files whose name contains this text.")
        self.txt_file_search.textChanged.connect(self._filter_files)
        self.tbl_files = self._make_table(
            ["File", "Size", "Confidence", "Closest Other Folder"],
            "Files in the selected folder, the files closest to another folder first.\n"
            "Confidence: how clearly the file belongs to this folder. 0 % means it sounds as close to the closest "
            "other folder as to this one; 100 % means it sits right at the center of this folder.\n"
            "Double-click a file to play it in the default media player and judge the grouping by ear.")
        header = self.tbl_files.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.tbl_files.cellDoubleClicked.connect(self._play_file)
        rv.addWidget(self.txt_file_search)
        rv.addWidget(self.tbl_files)
        self.results_splitter.addWidget(self.tbl_clusters)
        self.results_splitter.addWidget(right)
        self.results_splitter.setSizes([380, 700])
        v.addWidget(self.results_splitter)
        self.results_tabs.addTab(page, "Cluster Explorer")

        page = QWidget()
        v = QVBoxLayout(page)
        top = QHBoxLayout()
        self.cmb_issue_filter = QComboBox()
        self.cmb_issue_filter.addItems(ISSUE_FILTERS)
        self.cmb_issue_filter.setToolTip("Show only one category of problems.")
        self.cmb_issue_filter.currentIndexChanged.connect(self._refresh_issue_table)
        self.txt_issue_search = QLineEdit()
        self.txt_issue_search.setPlaceholderText("Search by file or reason...")
        self.txt_issue_search.setClearButtonEnabled(True)
        self.txt_issue_search.setToolTip("Show only the problems whose file or reason contains this text.")
        self.txt_issue_search.textChanged.connect(self._refresh_issue_table)
        self.btn_export_issues = self._tip(QPushButton("Export..."), "Save the visible problems to .txt or .csv.")
        self._set_icon(self.btn_export_issues, "export")
        self.btn_export_issues.clicked.connect(self.export_issues)
        self.lbl_issue_count = QLabel("0 problem(s)")
        top.addWidget(self.cmb_issue_filter)
        top.addWidget(self.txt_issue_search, 1)
        top.addWidget(self.lbl_issue_count)
        top.addWidget(self.btn_export_issues)
        v.addLayout(top)
        self.tbl_issues = self._make_table(["Kind", "File", "Reason"],
                                           "Exact reason for every failed, silent, skipped or colliding file.\n"
                                           "Double-click to show the file's folder.")
        self.tbl_issues.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_issues.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tbl_issues.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_issues.cellDoubleClicked.connect(self._open_issue_folder)
        v.addWidget(self.tbl_issues)
        self.results_tabs.addTab(page, "Problem Files")
        return self.results_tabs

    # ---------------- Settings ----------------
    def _build_settings_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)

        grp = QGroupBox("Output Folders")
        form = self._form(grp)
        self.txt_prefix = QLineEdit()
        self.txt_prefix.setFixedWidth(SPIN_WIDTH)
        self.txt_prefix.setMaxLength(100)
        self.txt_prefix.setValidator(FolderNameValidator(self.txt_prefix))
        self.txt_prefix.setToolTip("Name prefix of each cluster folder and playlist (for example 'Cluster_' creates "
                                   "'Cluster_01', 'Cluster_02'...).\nCharacters that are not allowed in folder "
                                   "names (< > : \" / \\ | ? *) cannot be typed.")
        form.addRow("Cluster Folder Prefix:", self.txt_prefix)
        self.cmb_output_collision = QComboBox()
        for key, label in OUTPUT_COLLISION_LABELS.items():
            self.cmb_output_collision.addItem(label + (" (default)" if key == "rename" else ""), key)
        self.cmb_output_collision.setToolTip(
            "What to do when 'Clusters_KXX' already exists in the output folder.\nThe audio file names are NEVER "
            "renamed: only the run folder can be renamed ('Clusters_KXX (1)').")
        form.addRow("When the Output Folder Exists:", self.cmb_output_collision)
        layout.addWidget(grp)

        grp = QGroupBox("FFmpeg")
        form = self._form(grp)
        self.txt_ffmpeg = QLineEdit()
        self.txt_ffmpeg.setPlaceholderText("Empty = find 'ffmpeg' automatically on the system PATH")
        self.txt_ffmpeg.setToolTip("FFmpeg executable used to decode formats that libsndfile cannot read "
                                   "(M4A, AAC, WMA, APE, WavPack and others).\nLeave it empty to find it "
                                   "automatically on the system PATH.")
        self.txt_ffmpeg.editingFinished.connect(self.refresh_status_bar)
        b = self._tip(QPushButton("Browse..."), "Choose the FFmpeg executable.")
        b.clicked.connect(self._browse_ffmpeg)
        row = QHBoxLayout()
        row.addWidget(self.txt_ffmpeg, 1)
        row.addWidget(b)
        form.addRow("FFmpeg Executable:", row)
        layout.addWidget(grp)

        grp = QGroupBox("File Types and Filters")
        v = QVBoxLayout(grp)
        grid = QGridLayout()
        self.chk_ext: dict[str, QCheckBox] = {}
        # Alphabetical, left to right. File types that need FFmpeg are drawn in a dimmer color.
        for i, ext in enumerate(sorted(STANDARD_EXTENSIONS)):
            needs = " (requires FFmpeg)" if ext in FFMPEG_EXTENSIONS else ""
            cb = self._tip(QCheckBox(ext), f"{EXTENSION_DESCRIPTIONS[ext]}{needs}. Include '{ext}' files when "
                                           "scanning the input folder.")
            cb.setProperty("needsFfmpeg", ext in FFMPEG_EXTENSIONS)
            self.chk_ext[ext] = cb
            grid.addWidget(cb, i // EXTENSION_COLUMNS, i % EXTENSION_COLUMNS)
        v.addLayout(grid)
        v.addWidget(help_label("File types shown in a dimmer color are decoded with the FFmpeg executable selected "
                               "above; the rest are decoded natively, without FFmpeg."))
        row = QHBoxLayout()
        for text, slot, tip in (("Select All", lambda: self._set_all_ext(True), "Enable every listed extension."),
                                ("Select None", lambda: self._set_all_ext(False), "Disable every listed extension."),
                                ("Reset to Defaults", self._reset_ext_defaults,
                                 "Restore the default extensions and remove the custom ones.")):
            btn = self._tip(QPushButton(text), tip)
            btn.clicked.connect(slot)
            row.addWidget(btn)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.txt_custom_ext = QLineEdit()
        self.txt_custom_ext.setPlaceholderText("Custom extension, for example .dsf")
        self.txt_custom_ext.setToolTip("Add another extension (the leading dot is optional; it is converted to "
                                       "lowercase).\nThe format must be decodable by libsndfile or FFmpeg.")
        self.txt_custom_ext.returnPressed.connect(self.add_custom_extension)
        b_add = self._tip(QPushButton("Add"), "Add the custom extension to the scan filter.")
        b_add.clicked.connect(self.add_custom_extension)
        b_rem = self._tip(QPushButton("Remove Selected"), "Remove the selected custom extension(s).")
        b_rem.clicked.connect(self.remove_custom_extension)
        row.addWidget(QLabel("Custom Extensions:"))
        row.addWidget(self.txt_custom_ext, 1)
        row.addWidget(b_add)
        row.addWidget(b_rem)
        v.addLayout(row)
        self.lst_custom_ext = QListWidget()
        self.lst_custom_ext.setMaximumHeight(52)
        self.lst_custom_ext.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.lst_custom_ext.setToolTip("Custom extensions included in the scan.")
        v.addWidget(self.lst_custom_ext)
        row = QHBoxLayout()
        self.txt_excluded = QLineEdit()
        self.txt_excluded.setPlaceholderText("Example: Podcasts, Samples, _Incoming")
        self.txt_excluded.setToolTip("Comma-separated subfolder names to ignore while scanning (not case-sensitive, "
                                     "matched at any depth).")
        row.addWidget(QLabel("Excluded Folder Names:"))
        row.addWidget(self.txt_excluded, 1)
        v.addLayout(row)
        layout.addWidget(grp)

        grp = QGroupBox("Database")
        form = self._form(grp)
        self.txt_db_path = QLineEdit()
        self.txt_db_path.setToolTip("Fingerprint database file. Empty = 'yamnet_embeddings_cache.db' next to the "
                                    "application.\nIts '.config.json' file is kept next to it.")
        b = self._tip(QPushButton("Browse..."), "Choose the database file.")
        b.clicked.connect(self.select_cache_db)
        row = QHBoxLayout()
        row.addWidget(self.txt_db_path, 1)
        row.addWidget(b)
        form.addRow("Database Path:", row)
        self.cmb_key_mode = QComboBox()
        for key, label in KEY_MODE_LABELS.items():
            self.cmb_key_mode.addItem(label, key)
        self.cmb_key_mode.setToolTip(
            "How each file is identified in the database.\n"
            "File name: survives moving files to other folders.\n"
            "Full path: distinguishes identical names in different folders.\n"
            "Content hash: survives renaming and moving, and identical copies share one fingerprint. Every file is "
            "read once to compute it (the hashes are remembered, so only new or modified files are read again).\n"
            "CRC-32, SHA-256 and the rest give the standard values, the same as any other checksum tool. "
            "Usually the disk, not the algorithm, limits the speed; XXH3-128 and BLAKE3 are the fastest.\n"
            "Changing this offers to convert the existing keys without analyzing the files again.")
        form.addRow("File Identification Key:", self.cmb_key_mode)
        self.cmb_db_collision = QComboBox()
        for key, label in DB_COLLISION_LABELS.items():
            self.cmb_db_collision.addItem(label + (" (default)" if key == "disambiguate_size" else ""), key)
        self.cmb_db_collision.setToolTip(
            "What to do when two different files produce the same key.\nAdd the file size: only the colliding files "
            "get '#<bytes>' appended to their key.\nSkip: the first file is kept and the others are skipped.\n"
            "Audio files are never renamed.")
        form.addRow("Key Collision Policy:", self.cmb_db_collision)
        self.spin_commit = self._spin(1, 100_000, "Save progress to the database every N analyzed files.\n"
                                                  "Lower values lose less work if the computer crashes.", " files")
        form.addRow("Save Progress Every:", self.spin_commit)
        layout.addWidget(grp)

        grp = QGroupBox("Database Backups")
        form = self._form(grp)
        self.chk_backup_enabled = self._tip(QCheckBox("Enable automatic database backups"),
                                            "Create consistent copies of the database periodically, even while it "
                                            "is in use (SQLite backup API).")
        form.addRow(self.chk_backup_enabled)
        self.spin_backup_minutes = self._spin(0, 10_080, "Create a backup every N minutes (0 = disabled).",
                                              " minutes", "Disabled")
        form.addRow("Back Up Every:", self.spin_backup_minutes)
        self.spin_backup_tracks = self._spin(0, 10_000_000, "Also create a backup after every N newly analyzed files "
                                                            "(0 = disabled).", " files", "Disabled")
        form.addRow("Or After Analyzing:", self.spin_backup_tracks)
        self.chk_backup_destructive = self._tip(QCheckBox("Back up automatically before destructive operations"),
                                                "Create a backup before database upgrades, key conversions, pruning "
                                                "and deleting or resetting the database.")
        form.addRow(self.chk_backup_destructive)
        self.txt_backup_folder = QLineEdit()
        self.txt_backup_folder.setPlaceholderText("Default: 'backups' folder next to the database")
        self.txt_backup_folder.setToolTip("Folder where backups are stored (empty = 'backups' next to the database).")
        b = self._tip(QPushButton("Browse..."), "Choose the backup folder.")
        b.clicked.connect(lambda: self._browse_into(self.txt_backup_folder, "Select Backup Folder"))
        row = QHBoxLayout()
        row.addWidget(self.txt_backup_folder, 1)
        row.addWidget(b)
        form.addRow("Backup Folder:", row)
        self.spin_backup_keep = self._spin(1, 1_000, "The oldest backups are deleted automatically above this number.",
                                           " backups")
        form.addRow("Backups to Keep:", self.spin_backup_keep)
        layout.addWidget(grp)

        grp = QGroupBox("General")
        form = self._form(grp)
        self.chk_prevent_sleep = self._tip(QCheckBox("Keep the computer awake while a task is running"),
                                           "Prevents Windows from going to sleep during long tasks "
                                           "(SetThreadExecutionState).")
        form.addRow(self.chk_prevent_sleep)
        self.chk_confirm_exit = self._tip(QCheckBox("Ask for confirmation before exiting, even when idle"),
                                          "Ask before closing the application even if no task is running.")
        form.addRow(self.chk_confirm_exit)
        self.btn_restore_defaults = self._tip(QPushButton("Restore Default Settings..."),
                                              self.act_restore_defaults.toolTip())
        self._set_icon(self.btn_restore_defaults, "restore")
        self.btn_restore_defaults.clicked.connect(self.restore_default_settings)
        form.addRow(self._row(self.btn_restore_defaults))
        layout.addWidget(grp)
        layout.addStretch(1)
        self._align_form_labels(content)
        return content

    # ---------------- Advanced ----------------
    def _build_advanced_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)

        grp = QGroupBox("Audio Analysis and Model")
        form = self._form(grp)
        form.addRow(warning_banner("Changing any setting in this section changes the acoustic fingerprints and "
                                   "requires resetting the database. You will always be asked before anything is "
                                   "deleted."))
        self.txt_model_id = QLineEdit()
        self.txt_model_id.setToolTip("KaggleHub handle of the YAMNet model.\nChanging it requires resetting the "
                                     "database.")
        form.addRow("YAMNet Model ID:", self.txt_model_id)
        self.cmb_inference = QComboBox()
        for key, label in INFERENCE_ENGINE_LABELS.items():
            available = key != "tensorflow" or tensorflow_available()
            self.cmb_inference.addItem(label if available else f"{label} (not included in this version)", key)
            if not available:  # The built application ships ONNX Runtime only.
                self.cmb_inference.model().item(self.cmb_inference.count() - 1).setEnabled(False)
        self.cmb_inference.setToolTip(
            "Library that runs the YAMNet model.\nONNX Runtime uses much less memory and disk space; it produces the "
            "same fingerprints as TensorFlow (differences below 0.00001), so the database stays valid.")
        form.addRow("Inference Engine:", self.cmb_inference)
        self.spin_duration = self._spin(0, 86_400, "Seconds analyzed from the center of each file.\n"
                                                   "0 = the whole file.\nChanging it requires resetting the database.",
                                        " seconds", "Whole file")
        form.addRow("Sample Duration:", self.spin_duration)
        self.spin_trim = self._spin(0, 120, "Leading and trailing silence quieter than this many decibels below "
                                            "the loudest peak is ignored.\n0 = disabled.\nChanging it requires "
                                            "resetting the database.", " decibels", "Disabled")
        form.addRow("Trim Silence Below Peak:", self.spin_trim)
        self.chk_rms = self._tip(QCheckBox("Normalize loudness before analysis (ReplayGain-style gated RMS)"),
                                 "Analyzes every file at a similar loudness, so quiet and loud masters are compared "
                                 "fairly.\nOnly the in-memory copy used for the analysis is changed: your audio "
                                 "files are NEVER modified.\nChanging it requires resetting the database.")
        form.addRow(self._stack(self.chk_rms, help_label("Applied in memory only: your audio files are never "
                                                         "modified.")))
        layout.addWidget(grp)

        grp = QGroupBox("Grouping Parameters")
        form = self._form(grp)
        self.cmb_normalization = QComboBox()
        for key, label in NORMALIZATION_LABELS.items():
            self.cmb_normalization.addItem(label, key)
            self.cmb_normalization.setItemData(self.cmb_normalization.count() - 1, NORMALIZATION_HELP[key],
                                               Qt.ToolTipRole)
        self.cmb_normalization.setToolTip("How the fingerprints are rescaled in memory before grouping. "
                                          "The database is not affected.\n\n" + "\n\n".join(
                                              f"{NORMALIZATION_LABELS[k]}: {t}" for k, t in NORMALIZATION_HELP.items()))
        self.lbl_norm_help = help_label("")
        self.cmb_normalization.currentIndexChanged.connect(self._update_normalization_help)
        form.addRow("Feature Normalization:", self._stack(self.cmb_normalization, self.lbl_norm_help))
        self.rb_minibatch = self._tip(QRadioButton(AUTOK_ENGINE_LABELS["minibatch"]), ENGINE_HELP["minibatch"])
        self.rb_full = self._tip(QRadioButton(AUTOK_ENGINE_LABELS["full"]), ENGINE_HELP["full"])
        self.engine_group = QButtonGroup(self)
        self.engine_group.addButton(self.rb_minibatch)
        self.engine_group.addButton(self.rb_full)
        self.rb_minibatch.toggled.connect(self._update_engine_enabled)
        self.lbl_engine_help = help_label("")
        form.addRow("Auto-K Engine:", self._stack(self._row(self.rb_minibatch, 16, self.rb_full),
                                                  self.lbl_engine_help))
        self.spin_batch = self._spin(1, 1_048_576, "Files per training batch for Mini-Batch K-Means.\n"
                                                   "Powers of 2 such as 1,024 or 2,048 make good use of the "
                                                   "processor cache.")
        form.addRow("Batch Size:", self.spin_batch)
        self.spin_ninit = self._spin(1, 1_000, "How many times Full K-Means restarts from different random "
                                               "starting points for each number of folders (the best run is kept).")
        form.addRow("Initializations per K:", self.spin_ninit)
        self.spin_sample = self._spin(0, 10_000_000, "Random files used to compute the Silhouette score of each "
                                                     "number of folders.\n0 = use every file (exact, slower).",
                                      " files", "All files (exact)")
        self.spin_sample.valueChanged.connect(self._update_sample_memory)
        self.lbl_sample_memory = QLabel()
        self.lbl_sample_memory.setObjectName("helpText")
        self.lbl_sample_memory.setToolTip("Approximate extra memory needed to score one number of folders.")
        form.addRow("Silhouette Sample Size:", self._row(self.spin_sample, 10, self.lbl_sample_memory))
        layout.addWidget(grp)

        grp = QGroupBox("Performance")
        form = self._form(grp)
        self.spin_workers = self._spin(1, 64, "Audio files decoded in parallel.\n1 = strictly sequential (one file "
                                              "at a time).\n2 is ideal for mechanical hard drives; 3 or 4 for SSDs.\n"
                                              "Each worker needs extra memory.", " workers")
        form.addRow("Decode Workers:", self.spin_workers)
        self.chk_reserve_memory = self._tip(
            QCheckBox("Reserve working memory for faster analysis"),
            "ONNX Runtime keeps its working buffers between files instead of freeing and allocating them again.\n"
            "Analysis is about 15% faster, but roughly 300 MB of memory stay reserved while the application "
            "runs.\nUncheck it on computers with little memory. The fingerprints are identical either way, so "
            "changing it never requires resetting the database.\nApplies to the ONNX Runtime engine only.")
        form.addRow(self._stack(self.chk_reserve_memory,
                                help_label("Faster when checked; lower memory use when unchecked. Results are "
                                           "identical.")))
        layout.addWidget(grp)
        layout.addStretch(1)
        self._align_form_labels(content)
        return content

    # ==================================================================
    # STATUS BAR AND TRAY
    # ==================================================================
    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        # The state always stays visible; the analysis summary is the first label to shrink (with '...').
        self.lbl_state = ElidedLabel("Ready", minimum_text="Shutting down...")
        self.lbl_state.setObjectName("stateLabel")
        self.lbl_state.setToolTip("What the application is doing right now.")
        self.lbl_db = ElidedLabel(minimum_text="Database: 00,000 files")
        self.lbl_db.setToolTip("Fingerprint database: number of analyzed files and size on disk.")
        self.lbl_backup = ElidedLabel(minimum_text="Last Backup: 00:00")
        self.lbl_backup.setToolTip("Time of the last automatic or manual database backup.")
        self.lbl_audio = ElidedLabel(minimum_text="Sample...")
        self.lbl_audio.setToolTip(self.AUDIO_SUMMARY_TIP)
        self.lbl_memory = ElidedLabel(minimum_text="Memory Usage: 0.00 GB private")
        self.lbl_memory.setToolTip("Memory used by this application right now (private bytes and working set).")
        self.lbl_ffmpeg = QLabel()
        sb.addWidget(self.lbl_state)
        for lbl in (self.lbl_db, self.lbl_backup, self.lbl_audio, self.lbl_memory, self.lbl_ffmpeg):
            sb.addPermanentWidget(lbl, 1 if lbl is self.lbl_audio else 0)

    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(self.app_icon, self)
        menu = QMenu(self)
        self.tray_act_toggle = menu.addAction(ICONS.get("layout"), "Show Window", self.toggle_window_from_tray)
        self.tray_act_pause = menu.addAction(ICONS.get("pause"), "Pause", self.toggle_pause)
        self.tray_act_cancel = menu.addAction(ICONS.get("cancel"), "Cancel Current Task", self.cancel_task)
        menu.addSeparator()
        menu.addAction(ICONS.get("exit"), "Exit", self._exit_from_tray)
        menu.aboutToShow.connect(self._update_tray_menu)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
