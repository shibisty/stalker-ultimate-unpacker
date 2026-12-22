"""Main window: start page (games, recent), browser (tree + preview + properties), unpacking, drag and drop."""
import html
import json
import os
import re
import time
import struct
import shutil
import tempfile

import numpy as np

from PyQt6.QtCore import QMimeData, QSettings, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QDrag, QGuiApplication
from PyQt6.QtWidgets import (QCheckBox, QApplication, QFileDialog, QFileIconProvider, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QScrollArea,
                             QStackedWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_NAME, APP_VERSION
from ..core import unpack
from ..core.archive import ACTIVITY, cache_dir, set_cache_dir
from ..core.vfs import VFS
from . import i18n, theme
from .clamp import CardButton, ClampLabel
from .i18n import tr
try:
    from .glview import GLView
except Exception:  # noqa: BLE001 - no QtOpenGL: the software view is used
    GLView = None
from .placing import PlacingMixin
from .previews import AudioView, HexView, ImageView, ModelView, TextView, decode_text, human, kind_of

PREVIEW_LIMIT = 256 * 1024 * 1024
NODE = Qt.ItemDataRole.UserRole

CARDS = [  # title, description key, badge key, id
    ("S.T.A.L.K.E.R.: Shadow of Chernobyl", "game.soc", "", "soc"),
    ("S.T.A.L.K.E.R.: Clear Sky", "game.cs", "", "cs"),
    ("S.T.A.L.K.E.R.: Call of Pripyat", "game.cop", "", "cop"),
    ("@game.builds_title", "game.builds", "badge.beta", "build"),
    ("@game.mods_title", "game.mods", "badge.beta", "mods"),   # Anomaly, Lost Alpha, LA DC, OLR checked in full
    ("S.T.A.L.K.E.R. Enhanced Edition", "game.ee", "badge.beta", "ee"),   # SoC, CS, CoP EE checked in full
    ("S.T.A.L.K.E.R. 2 (2011)", "game.s2_2011", "badge.beta", "s2_2011"),
    ("S.T.A.L.K.E.R. 2: Heart of Chornobyl", "game.s2", "badge.planned", "s2"),
    ("@game.any_title", "game.any", "", "any"),
]


class _Cancelled(Exception):
    pass


class Task(QThread):
    """Runs fn(progress_callback) in a thread."""
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object, object)  # result, error

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.cancel = False

    def run(self):
        try:
            self.done.emit(self.fn(self), None)
        except Exception as e:  # noqa: BLE001
            self.done.emit(None, e)


class Tree(QTreeWidget):
    """File tree; dragging items out extracts them to a temporary folder and hands the files to the target."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setColumnCount(2)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QTreeWidget.DragDropMode.DragOnly)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, self.header().ResizeMode.Stretch)
        self.header().setSectionResizeMode(1, self.header().ResizeMode.ResizeToContents)

    def nodes(self):
        return [i.data(0, NODE) for i in self.selectedItems() if i.data(0, NODE) is not None]

    def startDrag(self, _actions):
        nodes = self.nodes()
        if not nodes:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            base = os.path.join(cache_dir(), "drag")
            shutil.rmtree(base, ignore_errors=True)
            os.makedirs(base, exist_ok=True)
            d = tempfile.mkdtemp(dir=base)
            files = unpack.collect(nodes, self.win.mounted_archives())
            unpack.extract(files, d)
            urls = [QUrl.fromLocalFile(os.path.join(d, n)) for n in os.listdir(d)]
        finally:
            QApplication.restoreOverrideCursor()
        if not urls:
            return
        mime = QMimeData()
        mime.setUrls(urls)
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)



class _Card(CardButton, QPushButton):
    pass

class _Built:
    """Files of a level built by our xrLC, in the shape the export dialog takes (nothing left to recompute)."""

    def __init__(self, files):
        self.out = files
        self.done = {"collision": True, "ai": True, "graph": True, "light": True}
        self.ai_rects = []

    def moved_props(self, _key):
        return []

    def moved_objects(self, _key):
        return []


class MainWindow(PlacingMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        from ..core import workspace
        prof = workspace.profile_path()
        fresh = not os.path.isfile(prof)
        self.settings = QSettings(prof, QSettings.Format.IniFormat)     # unpacker.ini: the user's profile
        if fresh:
            workspace.migrate_registry(self.settings)
        self.save, self.save_source = {}, None                            # the .usave of the opened source
        self._carry_state = None                                          # cameras taken over by compiled <-> SDK
        self._view_node = None                                            # the 3D file the view shows
        self.vfs = None
        self.task = None
        self._search_mode = False
        self._cur = None
        self.icons = QFileIconProvider()
        i18n.set_language(self.settings.value("lang", self._default_lang()))
        self.theme = self.settings.value("theme", "dark")
        self.setAcceptDrops(True)
        self.resize(1360, 820)
        geo = self.settings.value("geometry")
        if geo:
            self.restoreGeometry(geo)
        self._sel_timer = QTimer(self)
        self._sel_timer.setSingleShot(True)
        self._sel_timer.setInterval(70)
        self._sel_timer.timeout.connect(self._show_current)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(300)
        self._filter_timer.timeout.connect(self._apply_filter)
        self._load_token = 0
        self._load_task = None
        self._base_rows = []
        self._bg = set()   # running background loads (kept referenced until they finish)
        self._info_cache = {}   # what was read once, kept until the files change (F5 / Cache -> Re-read drops it)
        self._load_show = QTimer(self)
        self._load_show.setSingleShot(True)
        self._load_show.setInterval(150)
        self._load_show.timeout.connect(lambda: self.views.setCurrentWidget(self.v_load))
        self._activity = QTimer(self)
        self._activity.setInterval(300)
        self._activity.timeout.connect(self._poll_activity)
        self._activity.start()
        if self.settings.value("cache_dir", ""):
            set_cache_dir(self.settings.value("cache_dir"))
        self.build_ui()

    @staticmethod
    def _default_lang():
        from PyQt6.QtCore import QLocale
        code = QLocale.system().name()[:2]
        return code if code in dict(i18n.languages()) else "en"

    # ------------------------------------------------------------------ UI
    def build_ui(self):
        """Menu bar, tool bar, the start page or the viewport in the centre, the panels in docks around it.
        Called again on a language or theme change: the dock layout is saved first and put back."""
        QApplication.instance().setStyleSheet(theme.qss(self.theme))
        old = getattr(self, "zones", None)
        if old is not None:
            old.save()
            for d in old.docks():
                self.removeDockWidget(d)
                d.setParent(None)          # gone at once: the new docks take the same names in the saved state
                d.deleteLater()
            old.deleteLater()
        if getattr(self, "toolbar", None) is not None:
            self.removeToolBar(self.toolbar)
            self.toolbar.setParent(None)
            self.toolbar.deleteLater()
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.stack.addWidget(self._start_page())
        self.stack.addWidget(self._centre_page())
        self._build_docks()
        self._build_menu()
        self._build_toolbar()
        self.statusBar().showMessage("")
        self.status_bar = QProgressBar()
        self.status_bar.setMaximumWidth(220)
        self.status_bar.setMaximumHeight(12)
        self.status_bar.setTextVisible(False)
        self.status_bar.hide()
        self.statusBar().addPermanentWidget(self.status_bar)
        self.zones.restore()
        if self.vfs:
            self._populate()
            self._set_page(1)
        else:
            self._set_page(0)
        self._update_title()

    # ---- the menu bar (File, Windows, Languages, Themes, Cache, Docs) and the tool bar
    def _act(self, text, slot, shortcut=None, tip=None):
        from PyQt6.QtGui import QAction
        a = QAction(text, self)
        a.triggered.connect(lambda _c=False: slot())
        if shortcut:
            a.setShortcut(shortcut)
        if tip:
            a.setToolTip(tip)
        return a

    def _build_menu(self):
        from PyQt6.QtGui import QAction, QActionGroup
        mb = self.menuBar()
        mb.clear()
        self.acts = acts = {
            "home": self._act(tr("menu.home"), self.go_home, "Ctrl+H"),
            "folder": self._act(tr("btn.open_folder"), self.choose_folder, "Ctrl+O"),
            "file": self._act(tr("btn.open_file"), self.choose_file, "Ctrl+Shift+O"),
            "unpack_sel": self._act(tr("btn.unpack_sel"), self.unpack_selected, "Ctrl+E"),
            "unpack_all": self._act(tr("btn.unpack_all"), self.unpack_all, "Ctrl+Shift+E"),
        }
        m = mb.addMenu(tr("menu.file"))
        m.addAction(acts["home"])
        m.addAction(acts["folder"])
        m.addAction(acts["file"])
        self.recent_menu = m.addMenu(tr("menu.recent"))
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        m.addSeparator()
        m.addAction(acts["unpack_sel"])
        m.addAction(acts["unpack_all"])
        m.addAction(self._act(tr("pack.disk"), self.pack_disk_folder))
        m.addSeparator()
        m.addAction(self._act(tr("da.menu"), self.decompile_all))
        m.addSeparator()
        m.addAction(self._act(tr("menu.exit"), self.close, "Ctrl+Q"))
        m = mb.addMenu(tr("menu.windows"))
        for d in self.zones.docks():
            m.addAction(d.toggleViewAction())
        m.addSeparator()
        m.addAction(self._act(tr("menu.reset_layout"), self.zones.reset))
        m = mb.addMenu(tr("menu.languages"))
        g = QActionGroup(self)
        for code, name in i18n.languages():
            a = QAction(name, self, checkable=True)
            a.setChecked(code == i18n.current)
            a.triggered.connect(lambda _c=False, c=code: self._set_lang(c))
            g.addAction(a)
            m.addAction(a)
        m = mb.addMenu(tr("menu.themes"))
        g = QActionGroup(self)
        for key in ("dark", "light"):
            a = QAction(tr("theme." + key), self, checkable=True)
            a.setChecked(self.theme == key)
            a.triggered.connect(lambda _c=False, k=key: self._set_theme(k))
            g.addAction(a)
            m.addAction(a)
        m = mb.addMenu(tr("menu.cache"))
        m.addAction(self._act(tr("btn.cache"), self._cache_dialog))
        m.addAction(self._act(tr("menu.reread"), self._reread, "F5", tr("menu.reread_tip")))
        m.setToolTipsVisible(True)
        mb.addAction(self._act(tr("menu.docs"), self._open_docs, "F1"))

    def _build_toolbar(self):
        from PyQt6.QtWidgets import QToolBar
        bar = QToolBar(tr("menu.toolbar"))
        bar.setObjectName("toolbar_main")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.toggleViewAction().setEnabled(False)
        for k in ("home", "folder", "file"):
            bar.addAction(self.acts[k])
        bar.addSeparator()
        bar.addAction(self.acts["unpack_sel"])
        bar.addAction(self.acts["unpack_all"])
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self.toolbar = bar

    def _fill_recent_menu(self):
        m = self.recent_menu
        m.clear()
        for path, game in self._recent()[:12]:
            m.addAction(f"{game}  —  {path}" if game else path).triggered.connect(lambda _c=False, p=path: self.open_path(p))
        if m.isEmpty():
            m.addAction(tr("menu.no_recent")).setEnabled(False)

    def _open_docs(self):
        from .docs_window import DocsWindow
        w = getattr(self, "_docs_win", None)
        if w is None or w.property("lang") != i18n.current:
            w = self._docs_win = DocsWindow(self)
            w.setProperty("lang", i18n.current)
        w.show()
        w.raise_()
        w.activateWindow()

    def _set_page(self, i):
        """0 - the start page (no panels around it), 1 - the viewport with the panels."""
        self.stack.setCurrentIndex(i)
        z = self.zones
        if i == 0 and not z.paused:
            z.save()
            z.paused = True
            self._docks_shown = [d for d in z.docks() if not d.isHidden()]
            for d in z.docks():
                d.hide()
        elif i == 1 and z.paused:
            for d in getattr(self, "_docks_shown", z.docks()):
                d.show()
            z.paused = False
        for k in ("unpack_sel", "unpack_all"):
            self.acts[k].setEnabled(i == 1)

    def _update_title(self, node=None):
        """The window title says what is open: the file, the game, its folder or archive."""
        parts = []
        node = node if node is not None else self._cur
        if node is not None and self.vfs is not None:
            parts.append(node.path or node.name)
        if self.vfs is not None:
            parts.append(f"{self.vfs.game[1] or tr('status.unknown_game')}  ·  {self.vfs.source}")
        parts.append(f"{APP_NAME} {APP_VERSION}")
        self.setWindowTitle("  —  ".join(parts))

    def _start_page(self):
        page = QWidget()
        page.setObjectName("page")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("page")
        scroll.setWidget(body)
        row = QHBoxLayout(body)
        row.addStretch(1)
        col = QVBoxLayout()
        col.setContentsMargins(16, 28, 16, 28)
        holder = QWidget()
        holder.setLayout(col)
        holder.setMaximumWidth(1100)
        holder.setMinimumWidth(640)
        row.addWidget(holder, 20)
        row.addStretch(1)

        head = QHBoxLayout()
        title = QLabel(f'{html.escape(APP_NAME)} <span style="font-size:12px;font-weight:400;color:{theme.palette()["muted"]}">v{APP_VERSION}</span>')
        title.setObjectName("title")
        head.addWidget(title)
        head.addStretch(1)
        col.addLayout(head)
        hint = QLabel(tr("start.hint"))
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        col.addWidget(hint)
        col.addSpacing(6)
        frow = QHBoxLayout()
        self.game_filter = QLineEdit()
        self.game_filter.setPlaceholderText(tr("start.filter"))
        self.game_filter.setClearButtonEnabled(True)
        self.game_filter.setMaximumWidth(420)
        self.game_filter.textChanged.connect(self._fill_cards)
        frow.addWidget(self.game_filter)
        b1 = QPushButton(tr("btn.open_folder"))
        b1.setObjectName("primary")
        b1.clicked.connect(self.choose_folder)
        b2 = QPushButton(tr("btn.open_file"))
        b2.clicked.connect(self.choose_file)
        frow.addWidget(b1)
        frow.addWidget(b2)
        frow.addStretch(1)
        col.addLayout(frow)
        self.cards_box = QVBoxLayout()
        col.addLayout(self.cards_box)
        col.addStretch(1)
        self._fill_cards()
        return page

    def _card(self, title, desc, badge="", last=False, path=False):
        b = _Card()
        b.setObjectName("card")
        b.setProperty("last", last)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setToolTip(f"<b>{html.escape(title)}</b><br>{html.escape(desc).replace(chr(10), '<br>')}")
        lay = QVBoxLayout(b)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(4)
        top = QHBoxLayout()
        # always 2 lines for the title and 2 for the text: cards keep one height, longer text ends with an ellipsis
        t = ClampLabel(title, 2, bold=True)
        top.addWidget(t, 1)
        if badge:
            bd = QLabel(badge)
            bd.setObjectName("badge")
            top.addWidget(bd, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(top)
        d = ClampLabel(desc, 2, rows=path)
        d.setProperty("muted", True)
        lay.addWidget(d)
        lay.addStretch(1)
        for w in (t, d):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        return b

    def _fill_cards(self):
        def clear(l):
            while l.count():
                it = l.takeAt(0)
                if it.widget():
                    it.widget().deleteLater()
                elif it.layout():
                    clear(it.layout())
        clear(self.cards_box)
        flt = self.game_filter.text().lower().replace(".", "").strip()
        match = lambda *s: not flt or any(flt in x.lower().replace(".", "") for x in s)  # noqa: E731

        def section(name, cards):
            if not cards:
                return
            h = QLabel(name.upper())
            h.setObjectName("h2")
            self.cards_box.addSpacing(12)
            self.cards_box.addWidget(h)
            grid = QGridLayout()
            grid.setSpacing(8)
            for i, c in enumerate(cards):
                grid.addWidget(c, i // 4, i % 4)
            for k in range(4):
                grid.setColumnStretch(k, 1)
            self.cards_box.addLayout(grid)

        recent = self._recent()
        rc = []
        for i, (path, game) in enumerate(recent[:8]):
            if match(path, game):
                c = self._card(game or os.path.basename(path), path + (f"\n{tr('start.last')}" if i == 0 else ""), last=i == 0,
                               path=True)
                c.clicked.connect(lambda _=False, p=path: self.open_path(p))
                rc.append(c)
        section(tr("start.recent"), rc)
        gc = []
        from ..core import plugin_api
        cards = CARDS[:-1] + [(p.title, p.card, p.badge, p.id) for p in plugin_api.plugins()] + CARDS[-1:]
        for title, dk, bk, gid in cards:
            title = tr(title[1:]) if title.startswith("@") else title
            if match(title, tr(dk)):
                c = self._card(title, tr(dk), tr(bk) if bk else "")
                c.clicked.connect(self.choose_file if gid == "any" else self.choose_folder)
                gc.append(c)
        section(tr("start.games"), gc)

    def _centre_page(self):
        """The centre: only the viewport (and the other previews); what is open is in the window title."""
        mid = QWidget()
        mid.setObjectName("page")
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        self.views = QStackedWidget()
        self.v_msg = QLabel(tr("view.empty"))
        self.v_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.v_msg.setProperty("muted", True)
        self.v_msg.setWordWrap(True)
        self.v_text, self.v_hex, self.v_image = TextView(), HexView(), ImageView()
        self.v_audio, self.v_model = AudioView(self.settings), ModelView()
        self.v_load = QWidget()
        ll2 = QVBoxLayout(self.v_load)
        ll2.addStretch(1)
        self.load_label = QLabel("")
        self.load_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
        self.load_label.setWordWrap(True)
        # three lines kept for the text and a fixed width: long file names and counters do not get cut or jump
        self.load_label.setFixedWidth(460)
        self.load_label.setMinimumHeight(self.load_label.fontMetrics().lineSpacing() * 3 + 6)
        self.load_bar = QProgressBar()
        self.load_bar.setFixedWidth(460)
        self.load_bar.setTextVisible(False)
        cancel = QPushButton(tr("unpack.cancel"))
        cancel.clicked.connect(self._cancel_load)
        for w in (self.load_label, self.load_bar, cancel):
            ll2.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        ll2.addStretch(2)
        self.v_gl = GLView() if GLView else None
        if self.v_gl is not None:            # one history of the scene's edits, Ctrl+Z / Ctrl+Y from anywhere
            from PyQt6.QtWidgets import QApplication as _QA
            _QA.instance().installEventFilter(self)
        if self.v_gl:
            self.v_gl.exportRequested.connect(self._export_level)
            self.v_gl.gameExportRequested.connect(self._export_sdk_to_game)
            self.v_gl.buildRequested.connect(self._build_level)
            self.v_gl.resetRequested.connect(self._reset_level)
            self.v_gl.recomputeRequested.connect(self._recompute)
            self.v_gl.sceneEdited.connect(self._recompute_state)
            self.v_gl.overlayRequested.connect(self._overlay_requested)
        self._level_ctx = None
        self._level_edit = None
        self._rc_job = None
        try:
            from .particles_view import ParticlesView
            self.v_particles = ParticlesView()
        except Exception:  # noqa: BLE001 - no OpenGL widgets: particle libraries open as hex
            self.v_particles = None
        for v in (self.v_msg, self.v_load, self.v_text, self.v_hex, self.v_image, self.v_audio, self.v_model) + \
                ((self.v_gl,) if self.v_gl else ()) + ((self.v_particles,) if self.v_particles else ()):
            self.views.addWidget(v)
        ml.addWidget(self.views, 1)
        return mid

    def _build_docks(self):
        """The panels: files (left), scene and properties (right), log (bottom) - each a dock, tabs dragged
        between zones, sizes and places kept in unpacker.ini."""
        from .zones import Zones
        self.zones = Zones(self, self.settings)
        # files: filter + tree
        left = QWidget()
        left.setObjectName("panel")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 6, 0)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText(tr("tree.filter"))
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(lambda _t: self._filter_timer.start())
        ll.addWidget(self.filter)
        self.found = QLabel("")
        self.found.setProperty("muted", True)
        self.found.hide()
        ll.addWidget(self.found)
        self.tree = Tree(self)
        self.tree.setHeaderLabels([tr("tree.name"), tr("tree.size")])
        self.tree.itemExpanded.connect(self._expand)
        self.tree.itemSelectionChanged.connect(self._sel_timer.start)
        self.tree.customContextMenuRequested.connect(self._menu)
        ll.addWidget(self.tree, 1)
        self.zones.add("files", left, tr("dock.files"))
        # scene: a level's objects, selectable and editable, with the view's transform panel
        self.scene_stack = QStackedWidget()
        self.scene_stack.setObjectName("panel")
        none = QLabel(tr("dock.no_scene"))
        none.setAlignment(Qt.AlignmentFlag.AlignCenter)
        none.setWordWrap(True)
        none.setProperty("muted", True)
        self.scene_stack.addWidget(none)
        self.outliner = None
        if self.v_gl:
            from .outliner import Outliner
            self.outliner = Outliner(self.v_gl)
            self.v_gl.dock_inspector(self.outliner.panel_slot)
            self.outliner.follow.setChecked(self.settings.value("outliner_follow", "false") in (True, "true"))
            self.outliner.follow.toggled.connect(lambda on: self.settings.setValue("outliner_follow", bool(on)))
            self.scene_stack.addWidget(self.outliner)
        self.zones.add("scene", self.scene_stack, tr("dock.scene"))
        # properties
        props_box = QWidget()
        props_box.setObjectName("panel")
        pl = QVBoxLayout(props_box)
        pl.setContentsMargins(8, 6, 8, 6)
        self.props = QTextBrowser()
        self.props.setFrameShape(QFrame.Shape.NoFrame)
        self.props.setOpenLinks(False)
        pl.addWidget(self.props, 1)
        self.zones.add("props", props_box, tr("prop.title"))
        # log: what the status bar said, kept
        from PyQt6.QtWidgets import QPlainTextEdit
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        for line in getattr(self, "_log_lines", []):
            self.log.appendPlainText(line)
        self.zones.add("log", self.log, tr("dock.log"))
        self._build_place_docks()
        try:
            self.statusBar().messageChanged.disconnect(self._log_status)
        except TypeError:
            pass
        self.statusBar().messageChanged.connect(self._log_status)

    def _log_status(self, text):
        text = (text or "").strip()
        if not text or text == getattr(self, "_log_last", None):
            return
        self._log_last = text
        line = time.strftime("%H:%M:%S  ") + text
        self._log_lines = (getattr(self, "_log_lines", []) + [line])[-5000:]
        self.log.appendPlainText(line)

    def _scene_shown(self, on):
        if self.outliner is not None:
            self.scene_stack.setCurrentWidget(self.outliner if on else self.scene_stack.widget(0))

    # ------------------------------------------------------------------ settings
    def _recent(self):
        try:
            return [r for r in json.loads(self.settings.value("recent_json", "[]")) if len(r) == 2 and os.path.exists(r[0])]
        except (ValueError, TypeError):
            return []

    def _set_theme(self, key):
        if key == self.theme:
            return
        self.theme = key
        self.settings.setValue("theme", self.theme)
        self._rebuild()

    def _set_lang(self, code):
        i18n.set_language(code)
        self.settings.setValue("lang", code)
        self._rebuild()

    def _rebuild(self):
        cur = self._cur
        self.v_audio.stop()
        self.build_ui()
        if cur is not None and self.vfs:
            self._preview(cur)

    def closeEvent(self, e):
        self._remember_view()
        job = getattr(self, "_bg_cancel", None)
        if job is not None:                 # a long job in the background (decompiling): it stops at its next step
            job["cancel"] = True
        self.settings.setValue("geometry", self.saveGeometry())
        self.zones.save()
        for t in list(self._bg) + ([self.task] if self.task else []):   # loads still running stop at their next step
            t.cancel = True
        for t in list(self._bg) + ([self.task] if self.task else []):
            t.wait(4000)
        self.v_audio.stop()
        shutil.rmtree(os.path.join(cache_dir(), "drag"), ignore_errors=True)
        super().closeEvent(e)

    # ------------------------------------------------------------------ opening
    def go_home(self):
        self.v_audio.stop()
        self._fill_cards()
        self._set_page(0)

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, tr("btn.open_folder"), self.settings.value("last_dir", ""))
        if d:
            self.open_path(d)

    def choose_file(self):
        f, _ = QFileDialog.getOpenFileName(self, tr("btn.open_file"), self.settings.value("last_dir", ""))
        if f:
            self.open_path(f)

    def open_path(self, path):
        if self.task:
            return
        path = os.path.abspath(path)
        if not os.path.exists(path):
            QMessageBox.warning(self, tr("err.title"), tr("err.open", p=path, e="not found"))
            return
        self.settings.setValue("last_dir", os.path.dirname(path))
        select = None
        target = path
        if os.path.isfile(path):
            from ..core.archive import is_archive_name
            with open(path, "rb") as f:
                magic = f.read(6)
            if not (is_archive_name(path) or magic[:4] in (b"PK\x03\x04", b"Rar!") or magic == b"7z\xbc\xaf\x27\x1c"):
                target, select = os.path.dirname(path), os.path.basename(path)   # a plain file: show it in its folder
        self.statusBar().showMessage(tr("status.opening", p=path))
        QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)

        def work(task):
            return VFS.mount(target, progress=lambda i, n, name: task.progress.emit(i, n, name), scan=select is None)

        self.task = Task(work, self)
        self.status_bar.setRange(0, 0)
        self.status_bar.show()

        def mount_progress(i, n, name):
            self.statusBar().showMessage(tr("status.mounting", name=name, i=i + 1, n=n))
            self.status_bar.setRange(0, n)
            self.status_bar.setValue(i + 1)
        self.task.progress.connect(mount_progress)
        self.task.done.connect(lambda v, err: self._mounted(v, err, path, select))
        self.task.start()

    def _mounted(self, vfs, err, path, select):
        QApplication.restoreOverrideCursor()
        self.status_bar.hide()
        self.task = None
        if err is not None:
            self.statusBar().showMessage("")
            QMessageBox.warning(self, tr("err.title"), tr("err.open", p=path, e=err))
            return
        if self.vfs:
            self.vfs.close()
        self._info_cache.clear()
        self._remember_view()
        self.vfs = vfs
        self._cur = None
        from ..core import workspace
        self.save_source, self.save = path, workspace.load_save(path)
        game = vfs.game[1]
        if select is None:
            self.settings.setValue("recent_json", json.dumps([[path, game]] + [r for r in self._recent() if r[0] != path][:11]))
        self._populate()
        self._set_page(1)
        after, self._after_mount = getattr(self, "_after_mount", None), None
        if after:                                              # the editor of an imported scene, or back from it
            QTimer.singleShot(0, lambda p=after: self._reveal(p))
        elif select is None and self.save.get("last_file"):   # what was open last time
            QTimer.singleShot(0, lambda p=self.save["last_file"]: self._reveal(p))
        if select:
            for i in range(self.tree.topLevelItemCount()):
                it = self.tree.topLevelItem(i)
                if it.text(0).lower() == select.lower():
                    self.tree.setCurrentItem(it)
                    self.tree.scrollToItem(it)
                    break

    def _populate(self):
        v = self.vfs
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.blockSignals(False)
        self._search_mode = False
        self.found.hide()
        self.tree.clear()
        self._add_children(self.tree.invisibleRootItem(), v.root)
        game = v.game[1] or tr("status.unknown_game")
        self._update_title()
        msg = tr("status.mounted", game=game, a=len(v.archives), f=sum(len(a.entries) for a in v.archives))
        if v.errors:
            msg += "  ·  " + tr("status.errors", n=len(v.errors)) + ": " + "; ".join(v.errors[:3])
        self.statusBar().showMessage(msg)
        self.views.setCurrentWidget(self.v_msg)
        self.v_msg.setText(tr("view.empty"))
        self.props.setHtml("")
        # one top folder (a single archive with "gamedata"): open it
        if self.tree.topLevelItemCount() == 1:
            self.tree.topLevelItem(0).setExpanded(True)

    def _item(self, node, label=None):
        it = QTreeWidgetItem([label or node.name, "" if node.is_dir else human(node.size)])
        it.setData(0, NODE, node)
        it.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        it.setIcon(0, self.icons.icon(QFileIconProvider.IconType.Folder if node.is_dir else QFileIconProvider.IconType.File))
        if node.expandable:
            it.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        return it

    def _add_children(self, parent_item, node):
        try:
            children = node.sorted_children()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, tr("err.title"), tr("err.open", p=node.name, e=e))
            return
        parent_item.addChildren([self._item(c) for c in children])

    def _expand(self, item):
        node = item.data(0, NODE)
        if node is None or item.childCount() or not node.expandable:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._add_children(item, node)
        finally:
            QApplication.restoreOverrideCursor()
        if not item.childCount():
            item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator)

    def _apply_filter(self):
        """The search runs in a worker (big games take a while); the answer for a text is kept until the files change."""
        if not self.vfs:
            return
        text = self.filter.text().strip()
        if len(text) < 2:
            if self._search_mode:
                self._populate_keep_filter()
            return
        limit = 3000
        self._search_token = getattr(self, "_search_token", 0) + 1
        token, vfs = self._search_token, self.vfs
        cache = self._info_cache.setdefault("search", {})
        if text.lower() in cache:
            self._search_done(token, text, cache[text.lower()], limit)
            return
        self.found.setText(tr("tree.searching"))
        self.found.show()
        task = Task(lambda _t: vfs.search(text, limit), self)
        task.done.connect(lambda res, err: err is None and vfs is self.vfs and
                          (cache.__setitem__(text.lower(), res), self._search_done(token, text, res, limit)))
        task.finished.connect(lambda: self._bg.discard(task))
        self._bg.add(task)
        task.start()

    def _search_done(self, token, text, res, limit):
        if token != self._search_token or self.filter.text().strip() != text:
            return   # typed on meanwhile
        self._search_mode = True
        self.tree.clear()
        self.tree.invisibleRootItem().addChildren([self._item(n, rel) for n, rel in res])
        self.found.setText(tr("tree.found_more", n=limit) if len(res) >= limit else tr("tree.found", n=len(res)))
        self.found.show()

    def _populate_keep_filter(self):
        self._search_mode = False
        self.found.hide()
        self.tree.clear()
        self._add_children(self.tree.invisibleRootItem(), self.vfs.root)

    # ------------------------------------------------------------------ preview
    def _show_current(self):
        it = self.tree.currentItem()
        node = it.data(0, NODE) if it else None
        if node is not None and node is not self._cur:
            self._preview(node)

    def _row(self, k, v):
        return f'<tr><td style="color:{theme.palette()["muted"]};padding:2px 10px 2px 0;white-space:nowrap">{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>'

    # ------------------------------------------------------------------ saves
    def _remember_view(self):
        """The 3D file on screen: its views go into the save (and the save to disk)."""
        node = self._view_node
        if node is None or self.save_source is None or self.v_gl is None or not self.v_gl.ok:
            return
        try:
            self.save.setdefault("files", {})[node.path] = self.v_gl.view_state()
        except Exception:  # noqa: BLE001 - nothing to keep
            return
        self._write_save()

    def _write_save(self):
        if self.save_source is not None:
            from ..core import workspace
            workspace.write_save(self.save_source, self.save)

    def _restore_view(self, node):
        """After a 3D file is shown: its saved views, or the cameras carried over from its compiled / SDK twin."""
        self._view_node = node
        carry, self._carry_state = self._carry_state, None
        if carry is not None:
            self.v_gl.apply_view_state(carry, cameras_only=True)
            return
        st = (self.save.get("files") or {}).get(node.path)
        if st:
            self.v_gl.apply_view_state(st)

    def _reveal(self, path):
        """Open the tree down to a file and show it."""
        parts = [p for p in path.split("/") if p]
        parent = self.tree.invisibleRootItem()
        it = None
        for part in parts:
            found = None
            if parent is not self.tree.invisibleRootItem() and not parent.childCount():
                self._expand(parent)
            for i in range(parent.childCount()):
                c = parent.child(i)
                n = c.data(0, NODE)
                if n is not None and n.name.lower() == part.lower():
                    found = c
                    break
            if found is None:
                return False
            if found is not it and parent is not self.tree.invisibleRootItem():
                parent.setExpanded(True)
            it, parent = found, found
        if it is not None:
            self.tree.setCurrentItem(it)
            self.tree.scrollToItem(it)
            return True
        return False

    def _preview(self, node):
        """Show a file: the properties at once, the content after a background load (reading from an archive,
        unpacking, parsing a model or a level) - the window stays responsive, a progress bar shows the stages."""
        prev = self._cur.path if getattr(self, "_cur", None) is not None else None
        self._remember_view()
        self._view_node = None
        if self.save_source is not None and node is not None and not node.is_dir:
            self.save["last_file"] = node.path
            self._write_save()
        self._cur = node
        self._load_token += 1
        if self._load_task is not None:
            self._load_task.cancel = True   # the old load stops at its next stage; its result is dropped
        self.v_audio.stop()
        if self.outliner is not None:
            self._scene_shown(False)
        self._set_place_ctx(None)
        self._gl_was = bool(self.v_gl and self.views.currentWidget() is self.v_gl)
        if self._gl_was and getattr(self.v_gl, "_scene", None) is not None and prev:
            self._gl_last = prev                 # the scene shown: a failed open can bring it back
        if self._gl_was:
            self.v_gl.clear()   # free the buffers of the previous model or level
        self._update_title(node)
        rows = [(tr("prop.path"), node.path)]
        if node.is_dir:
            rows.append((tr("prop.type"), tr("prop.folder")))
            self._msg(node.name)
            self._set_props(rows)
            return
        rows.append((tr("prop.size"), f"{human(node.size)} ({node.size})" if node.size >= 0 else "?"))
        if node.archive is not None:
            e = node.entry
            rows.append((tr("prop.source"), node.archive.name))
            if e.packed and e.packed != e.real:
                rows.append((tr("prop.packed"), human(e.packed)))
            rows.append((tr("prop.method"), {"lzo": "LZO1X", "lzhuf": "LZHUF", None: tr("prop.none")}.get(e.method, e.method)))
            if e.crc is not None:
                rows.append((tr("prop.crc"), f"{e.crc:08X}"))
        else:
            rows.append((tr("prop.source"), tr("prop.disk")))
            if node.shadow:
                rows.append(("", tr("prop.overrides", a=node.shadow)))
        self._set_props(rows)
        self._base_rows = rows
        if node.size > PREVIEW_LIMIT and not node.is_archive:
            self._msg(tr("view.too_big", s=human(node.size)))
            return
        token, gl = self._load_token, bool(self.v_gl and self.v_gl.ok)
        hit = self._cache_get(node)
        if hit is not None:            # read before and not changed since: shown at once, no reading or parsing
            self._load_done(token, node, hit, None)
            return
        self.load_label.setText(tr("load.reading", name=node.name))
        self.load_bar.setRange(0, 0)
        self._load_show.start()   # the progress page appears only if the load takes a while (no flicker)
        task = Task(lambda t: self._load(node, t, gl), self)
        task.progress.connect(lambda d, n, text: self._load_progress(token, d, n, text))
        task.done.connect(lambda res, err: self._load_done(token, node, res, err))
        task.finished.connect(lambda: self._bg.discard(task))
        self._bg.add(task)
        self._load_task = task
        task.start()

    def _set_props(self, rows):
        self.props.setHtml('<table cellspacing="0">' + "".join(self._row(k, v) for k, v in rows) + "</table>")

    def _load_progress(self, token, done, total, text):
        if token != self._load_token:
            return
        self.load_label.setText(text)
        self.load_bar.setRange(0, total)
        self.load_bar.setValue(done)
        self.statusBar().showMessage(text)

    def _poll_activity(self):
        """An archive block being unpacked (reading from a solid .7z): shown on the loading page and the status bar."""
        a = ACTIVITY
        if not a["text"]:
            if getattr(self, "_activity_shown", False):   # the pass is over: its line goes away
                self._activity_shown = False
                self.statusBar().clearMessage()
            return
        text = tr("load.unpacking", name=a["text"], pct=a["pct"]) if a["pct"] >= 0 else tr("load.unpacking0", name=a["text"])
        self._activity_shown = True
        self.statusBar().showMessage(text)
        if self.views.currentWidget() is self.v_load:
            self.load_label.setText(text)
            if a["pct"] >= 0:
                self.load_bar.setRange(0, 100)
                self.load_bar.setValue(a["pct"])

    def _cache_dialog(self):
        d = cache_dir()

        def size_of(path):
            total = 0
            for root, _dirs, files in os.walk(path):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            return total
        box = QMessageBox(self)
        box.setWindowTitle(tr("cache.title"))
        used = size_of(d)
        box.setText(tr("cache.text", path=d, size=human(used), free=human(shutil.disk_usage(d).free)))
        b_change = box.addButton(tr("cache.change"), QMessageBox.ButtonRole.ActionRole)
        b_open = box.addButton(tr("cache.open"), QMessageBox.ButtonRole.ActionRole)
        b_clear = box.addButton(tr("cache.clear"), QMessageBox.ButtonRole.DestructiveRole)
        b_default = box.addButton(tr("cache.default"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        c = box.clickedButton()
        if c is b_change:
            nd = QFileDialog.getExistingDirectory(self, tr("cache.change"), d)
            if nd:
                nd = os.path.join(nd, "StalkerUltimateUnpacker") if os.path.basename(nd) != "StalkerUltimateUnpacker" else nd
                set_cache_dir(nd)
                self.settings.setValue("cache_dir", nd)
        elif c is b_default:
            set_cache_dir(None)
            self.settings.setValue("cache_dir", "")
        elif c is b_open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))
        elif c is b_clear:
            if QMessageBox.question(self, tr("cache.title"), tr("cache.confirm", size=human(used))) == QMessageBox.StandardButton.Yes:
                for name in os.listdir(d):
                    p = os.path.join(d, name)
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)

    def _cancel_load(self):
        if self._load_task is not None:
            self._load_task.cancel = True
        self._load_token += 1
        self._load_show.stop()
        self._msg(tr("load.cancelled"))
        self.statusBar().clearMessage()

    def _msg(self, text):
        self.v_msg.setText(text)
        self.views.setCurrentWidget(self.v_msg)

    # ---- worker thread: no widgets here
    def _load(self, node, task, gl):
        def stage(i, n, text):
            if task.cancel:
                raise _Cancelled()
            task.progress.emit(i, n, text)
        if node.is_archive:
            stage(0, 1, tr("load.archive", name=node.name))
            node.ensure_listed()
            return {"kind": "archive", "arc": node.opened}
        if gl and node.name.lower().endswith(".xprj"):
            return self._load_xr2_level(node, stage)
        if gl and node.name.lower().endswith(".level") and node.size < (4 << 20):
            head = node.read_head(64)
            if head.lstrip().startswith(b"["):        # an SDK scene saved as LTX (SDK 0.7, IX-Ray, our decompiler)
                return self._load_sdk_level(node, stage)
        if gl:                                                     # another game's level (a plugin's)
            from ..core import plugin_api
            pl, h = plugin_api.level_of(node, self.vfs)
            if pl is not None:
                return self._load_plugin_level(pl, h, node, stage)
        if gl and node.name.lower() == "level" and node.parent is not None:
            node.parent.ensure_listed()
            head = node.read_head(16)
            if len(head) >= 8 and int.from_bytes(head[:4], "little") & 0x7FFFFFFF < 64:
                return self._load_level(node, stage)
        stage(0, 2, tr("load.reading", name=node.name))
        data = node.read()
        stage(1, 2, tr("load.parsing", name=node.name))
        if node.name.lower().endswith(".xr") and self.v_particles is not None and data[:4] == b"\x01\0\0\0":
            from ..core import particles
            try:
                lib = particles.parse_library(data)
                if lib["effects"] or lib["groups"]:
                    return {"kind": "particles", "lib": lib, "res": self._resolver(node)}
            except (particles.ParticleError, ValueError):
                pass
        if node.name.lower().endswith(".fog_vol"):   # OGSR: binary fog volumes, shown decoded as LTX
            try:
                from ..core import ogsr
                return {"kind": "text", "text": ogsr.fog_vol_text(data), "enc": tr("prop.decoded")}
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
        from ..core import plugin_api
        for pl in plugin_api.plugins():              # an image of another game (Metro's texture pieces...)
            try:
                img_ = pl.load_image(node, self.vfs)
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
            if img_:
                img, info = ImageView.decode(img_, node.name.rsplit(".", 1)[0] + ".dds")
                return {"kind": "image", "img": img, "info": info}
        kind = kind_of(node.name, data[:4096])
        low_ = node.name.lower()
        if kind != "model" and any(low_.endswith(x) for p_ in plugin_api.plugins() for x in p_.model_exts):
            kind = "model"                           # another game's model format (a plugin's)
        if kind == "image":
            try:
                img, info = ImageView.decode(data, node.name)
                return {"kind": "image", "img": img, "info": info}
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
        if kind == "model":
            try:
                m = self._parse_model(node, data)
                res = (m["plugin"].model_resolver(node, self.vfs) if m.get("plugin") else None) or \
                    self._resolver(node, [m["tex_base"]] if m.get("tex_base") else ())
                prep = GLView.prepare_scene(m["meshes"]) if gl else None
                return {"kind": "model", "m": m, "res": res, "prep": prep}
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
        if kind == "text":
            text, enc = decode_text(data)
            return {"kind": "text", "text": text, "enc": enc}
        return {"kind": kind, "data": data}

    def _xr2_reader(self):
        vfs = self.vfs

        def read(path):
            n = vfs.find(path)
            return n.read() if n is not None and not n.is_dir else None
        return read

    def _parse_model(self, node, data):
        from ..core import ogf
        low = node.name.lower()
        from ..core import plugin_api
        for pl in plugin_api.plugins():              # another game's model
            m_ = pl.load_model(node, data, self.vfs)
            if m_ is not None:
                m_["plugin"] = pl
                return m_
        if low.endswith((".model", ".skinned_model")):
            from ..core import xr2
            m = xr2.build_model(data, node.path, self._xr2_reader())
            m.update(format="X-Ray 2.0", type="skinned_model" if m["skinned"] else "model", bones=[], motion_refs=[])
            root, _ = xr2.split_model_path(node.path)
            m["tex_base"] = (root or "") + "sources/"
            return m
        if low.endswith(".terr"):
            from ..core import xr2
            kx, _, kz = low[:-5].partition("_")
            cell = xr2.parse_terrain_cell(data)
            meshes = xr2.terrain_meshes([(int(kx) if kx.lstrip("-").isdigit() else 0, int(kz) if kz.lstrip("-").isdigit() else 0, cell)])
            i = node.path.lower().rfind("sources/")
            return {"format": "X-Ray 2.0 .terr", "type": tr("prop.terrain"), "meshes": meshes, "bones": [], "motion_refs": [],
                    "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes),
                    "tex_base": node.path[:i + 8] if i >= 0 else ""}
        if node.name.lower().endswith(".dm"):
            from ..core import details
            dm = details.dm_mesh(data)
            return {"format": "DM", "type": dm["shader"].replace(" details", ""), "meshes": [dm], "bones": [], "motion_refs": [],
                    "verts": len(dm["pos"]), "tris": len(dm["idx"])}
        if len(data) > 8 and data[8] in (2, 3):   # OGF v2/v3: the 2001 demos and the builds up to 2004
            from ..core import ogf_old
            parent = node.parent

            def child(name):
                if parent is None:
                    return None
                parent.ensure_listed()
                c = (parent.children or {}).get(name.lower())
                return c.read() if c is not None and not c.is_dir else None
            m = ogf_old.parse(data, child)
            m["format"] = f"OGF v{m['version']}"
            m["motion_refs"] = []
            if not m["meshes"]:
                raise ValueError(tr("view.no_mesh"))
            return m
        m = ogf.parse(data)
        m["format"] = f"OGF v{m['version']}"
        return m

    def _load_level(self, node, stage):
        from ..core import level, level_old
        N = 6
        geom = (node.parent.children or {}).get("level.geom")
        self.vfs.prefetch([c for c in (node.parent.children or {}).values() if not c.is_dir])   # the level's files in one pass
        stage(0, N, tr("load.reading", name="level"))
        data = node.read()
        ver = level_old.version_of(data)
        if ver is None:
            raise level.LevelError(tr("view.bad_level"))
        if ver <= 12:   # builds up to 2004: the geometry is in the `level` file itself
            stage(2, N, tr("load.geometry"))
            r = level_old.parse(data)
        elif geom is None:
            raise level.LevelError(tr("view.no_geom"))
        else:
            stage(1, N, tr("load.reading", name="level.geom"))
            g = geom.read()
            stage(2, N, tr("load.geometry"))
            r = level.parse(data, g)
        stage(3, N, tr("load.materials"))
        res = self._resolver(node, [node.parent.path + "/"])
        terrain = self._level_materials(node, r["meshes"], res)
        grass = None
        det, cf = (node.parent.children or {}).get("level.details"), (node.parent.children or {}).get("level.cform")
        if det is not None:
            stage(4, N, tr("load.grass"))
            cform = r.get("cform") or (cf.read() if cf is not None else None)   # early builds: collision inside `level`
            if cform:
                try:
                    from ..core import details
                    gm, grass = details.build(det.read(), cform, 3_000_000)
                    r["meshes"] += gm
                except Exception as e:  # noqa: BLE001 - the level is shown without grass
                    grass = str(e)
        sp = (node.parent.children or {}).get("level.spawn")
        r["spawn"] = None
        if sp is not None and "instances" in r:
            stage(5, N, tr("load.spawn"))
            try:
                r["spawn"] = self._level_spawn(node, sp, r)
            except Exception as e:  # noqa: BLE001 - the level is shown without spawn objects
                r["spawn"] = {"error": str(e)}
        ps = (node.parent.children or {}).get("level.ps_static")
        r["particles"] = None
        if ps is not None and "instances" in r:
            try:
                r["particles"] = self._level_particles(node, ps, r)
            except Exception as e:  # noqa: BLE001 - the level is shown without its particles
                r["particles"] = {"error": str(e)}
        r["sky"] = self._sky_catalog(node)
        stage(5, N, tr("load.vertices"))
        r["prep"] = GLView.prepare_scene(r["meshes"], r.get("instances"))
        # every texture of the level asked for now: a solid 7z cuts them out while the geometry goes to the card
        res.prefetch(sorted({t for c in r["prep"]["cpu"] for t in c["tex"] if t}))
        return {"kind": "level", "r": r, "res": res, "terrain": terrain, "grass": grass, "node": node}

    def _load_plugin_level(self, pl, handle, node, stage):
        """a level of another game (its plugin reads it) for the viewport"""
        r, res = pl.load_level(handle, node, self.vfs, stage)
        r.setdefault("visuals", 0)
        r.setdefault("shown", 0)
        r.setdefault("skipped", 0)
        r.setdefault("version", 0)
        r["plugin"], r["plugin_handle"] = pl, handle
        r["spawn"] = None
        r["particles"] = None
        r["sky"] = []
        r["prep"] = GLView.prepare_scene(r["meshes"], r.get("instances"))
        r["prep"]["start"] = r.get("start")
        return {"kind": "level", "r": r, "res": res, "terrain": "", "grass": None, "node": node}

    SPAWN_MODELS, SPAWN_TRIS = 800, 2_500_000
    MARKER = (np.array([[x, y, z] for x in (-.25, .25) for y in (0, .5) for z in (-.25, .25)], np.float32),
              np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32))

    @staticmethod
    def _gamedata_root(path):
        """'gamedata/levels/x/level' -> 'gamedata/'; 'levels/x/level' -> ''."""
        i = path.lower().rfind("levels/")
        return path[:i] if i >= 0 else ""

    def _level_spawn(self, node, sp_node, r):
        """Objects of level.spawn as movable instances: their models (meshes/*.ogf) where there are any, a small box
        where there are none (restrictors, anomalies, smart covers...). The meshes are appended to r["meshes"]."""
        from ..core import ogf, spawn
        from .glview import compose
        root = self._gamedata_root(node.path)
        objs = spawn.level_spawn(sp_node.read())

        def find(v):
            for b in (root + "meshes/", node.parent.path + "/"):
                f = self.vfs.find(b + v)
                if f is not None and not f.is_dir:
                    return f
            return None
        vis = [spawn.visual_of(o, lambda v: find(v) is not None) for o in objs]
        want = sorted({v for v in vis if v})[:self.SPAWN_MODELS]
        nodes = {v: find(v) for v in want}
        self.vfs.prefetch(list(nodes.values()))
        models, tris = {}, 0
        for v in want:
            try:
                m = ogf.parse(nodes[v].read())["meshes"]
            except Exception:  # noqa: BLE001 - shown as a box
                continue
            models[v] = m
        groups = {}
        base = len(r["instances"])
        insts = []
        for o, v in zip(objs, vis):
            meshes = models.get(v)
            n = sum(len(m["idx"]) for m in meshes) if meshes else 12
            if meshes and tris + n > self.SPAWN_TRIS:
                meshes = None
            tris += n if meshes else 12
            ang = o["angle"]
            M = compose(np.array(o["pos"], np.float64), (ang[1], ang[0], ang[2]), np.ones(3))
            k = base + len(insts)
            I = {"kind": "spawn", "matrix": M, "matrix0": M.copy(), "parts": [], "id": k, "obj": o,
                 "name": o["name"], "section": o["section"], "visual": v if meshes else None}
            R, t = M[:3, :3].astype(np.float32), M[3, :3].astype(np.float32)
            for m in meshes or [{"pos": self.MARKER[0], "nor": self.MARKER[0] * 2, "uv": np.zeros((8, 2), np.float32),
                                 "idx": self.MARKER[1], "texture": "", "shader": "marker"}]:
                key = (m.get("texture", ""), m.get("shader", ""))
                gr = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "inst": [], "n": 0})
                pos0, nor0 = np.asarray(m["pos"], np.float32), np.asarray(m["nor"], np.float32)
                I["parts"].append({"shader": key, "first": gr["n"], "count": len(pos0), "pos0": pos0, "nor0": nor0})
                gr["pos"].append(pos0 @ R + t)
                gr["nor"].append(nor0 @ R)
                gr["uv"].append(np.asarray(m["uv"], np.float32))
                gr["idx"].append(np.asarray(m["idx"], np.int64).reshape(-1, 3) + gr["n"])
                gr["inst"].append(np.full(len(gr["idx"][-1]), k, np.int32))
                gr["n"] += len(pos0)
            insts.append(I)
        mesh_of = {}
        for key, gr in groups.items():
            mesh_of[key] = len(r["meshes"])
            r["meshes"].append({"pos": np.concatenate(gr["pos"]), "nor": np.concatenate(gr["nor"]), "uv": np.concatenate(gr["uv"]),
                                "idx": np.concatenate(gr["idx"]), "inst": np.concatenate(gr["inst"]),
                                "texture": key[0], "shader": key[1]})
        for I in insts:
            I["parts"] = [dict(p, mesh=mesh_of[p["shader"]]) for p in I["parts"]]
        r["instances"] += insts
        return {"objects": len(objs), "models": sum(1 for I in insts if I["visual"]), "unique": len(models),
                "path": sp_node.path}

    def particle_library(self, node):
        """particles.xr of the game the file belongs to, parsed once (None when there is none)."""
        from ..core import particles
        root = self._gamedata_root(node.path)
        for path in (root + "particles.xr", "gamedata/particles.xr", "particles.xr"):
            f = self.vfs.find(path)
            if f is not None and not f.is_dir:
                cache = getattr(self, "_ps_libs", None)
                if cache is None:
                    cache = self._ps_libs = {}
                if f.path not in cache:
                    try:
                        cache[f.path] = particles.parse_library(f.read())
                    except (particles.ParticleError, ValueError):
                        cache[f.path] = None
                return cache[f.path]
        return None

    def _sky_catalog(self, node):
        """Weathers and sky cube maps of the game the level belongs to (an SDK scene in rawdata/: the game next to it)."""
        from ..core import sky
        root = self._gamedata_root(node.path)
        if "rawdata/" in node.path:
            root = node.path.split("rawdata/")[0] + "gamedata/"
        vfs = self.vfs

        def read(p):
            n = vfs.find(root + p)
            return n.read() if n is not None and not n.is_dir else None

        def listdir(p):
            n = vfs.find((root + p).rstrip("/"))
            if n is None or not n.is_dir:
                return []
            n.ensure_listed()
            return [c.name for c in (n.children or {}).values() if not c.is_dir]
        try:
            return sky.catalog(read, listdir)
        except Exception:  # noqa: BLE001 - the level is shown without the sky menu
            return []

    def _sdk_particle_lib(self, node):
        """An SDK scene in rawdata/: the particles of the game next to it."""
        lib = self.particle_library(node)
        if lib is None and "rawdata/" in node.path:
            twin = self.vfs.find(node.path.split("rawdata/")[0] + "gamedata/particles.xr")
            if twin is not None:
                return self.particle_library(twin)
        return lib

    def _level_particles(self, node, ps_node, r):
        """level.ps_static -> one small box per particle object (kind "ps", "ps_ref" = its effect or group), played by
        the view around the camera."""
        from ..core import particles
        items = particles.parse_ps_static(ps_node.read())
        lib = self.particle_library(node)
        base = len(r["instances"])
        v0, f0 = self.MARKER
        pos, nor, idx, inst = [], [], [], []
        insts = []
        for i, it in enumerate(items):
            M = np.asarray(it["matrix"], np.float64).copy()
            M[:, 3] = (0, 0, 0, 1)
            k = base + i
            R, t = M[:3, :3].astype(np.float32), M[3, :3].astype(np.float32)
            insts.append({"kind": "ps", "matrix": M, "matrix0": M.copy(), "id": k, "name": it["name"],
                          "section": it["name"], "ps_ref": it["name"], "visual": None,
                          "parts": [{"shader": ("", "marker"), "first": i * 8, "count": 8, "pos0": v0 * 0.6,
                                     "nor0": v0 * 2}]})
            pos.append(v0 * 0.6 @ R + t)
            nor.append(v0 * 2 @ R)
            idx.append(f0.astype(np.int64) + i * 8)
            inst.append(np.full(len(f0), k, np.int32))
        if insts:
            mi = len(r["meshes"])
            r["meshes"].append({"pos": np.concatenate(pos), "nor": np.concatenate(nor), "uv": np.zeros((len(items) * 8, 2), np.float32),
                                "idx": np.concatenate(idx), "inst": np.concatenate(inst), "texture": "", "shader": "marker"})
            for I in insts:
                I["parts"] = [dict(p, mesh=mi) for p in I["parts"]]
            r["instances"] += insts
        known = sum(1 for it in items if lib and (it["name"] in lib["groups"] or it["name"] in lib["effects"]))
        return {"objects": len(items), "known": known, "lib": lib}

    def _show_outliner(self, instances):
        if self.outliner is None:
            return
        if not instances:
            self._scene_shown(False)
            return
        self.outliner.fill(self.v_gl.instances())
        self._scene_shown(True)

    def _export_level(self):
        """The moved props and spawn objects -> level, level.spawn and all.spawn in a folder taken as gamedata,
        with whatever was recomputed (level.cform, level.ai, the game graph)."""
        from .export_dialog import ExportDialog
        ctx = self._level_ctx
        g = self.v_gl
        if getattr(self, "_sdk_ctx", None) is not None and (g.edited or self._placed_list()):
            self._save_sdk_scene()
            return
        if ctx is None or not g.edited:
            return
        ExportDialog(self, self.vfs, ctx, g.instances(), set(g.edited), self._level_edit, placer=self).exec()

    def _export_sdk_to_game(self):
        """SDK scene -> its compiled level: moved static objects, props and spawn objects, placed spawn objects;
        prepared in a worker (the compiled level is cut into the scene's objects again), then the export dialog."""
        from . import game_export
        from .export_dialog import ExportDialog
        ctx = getattr(self, "_sdk_ctx", None)
        if ctx is not None and self._foreign_points(ctx["node"]) is not None:
            self._foreign_to_game(ctx["node"])
            return
        twin = self._twin(ctx["node"]) if ctx else None
        if twin is None:
            QMessageBox.information(self, tr("ge.button"), tr("ge.no_twin"))
            return
        if self.v_gl.edited:                 # the scene is saved first, no question: what goes to the game is on disk
            self._save_sdk_scene()
            if self.v_gl.edited:             # not saved (no folder chosen): nothing goes
                return
        root = self._gamedata_root(twin.path)
        level_dir = twin.parent.path[len(root):] + "/"
        from ..core import export_base
        # the export starts from the game's own files, not from what an earlier export wrote
        base = export_base.LevelBase(self.vfs, root, export_base.disk_gamedata(self.vfs, root), level_dir)
        read = base.read
        scene = self.v_gl.instances()
        # what has to be done is decided here, not asked: a level our builder made, new static geometry or changed
        # lamps need the whole level built again; everything else is patched into the game's level
        why = None
        if base.ours(level_dir + "level"):
            cur, orig = base.current(level_dir + "level"), base.read(level_dir + "level")
            if cur and orig and abs(len(cur) - len(orig)) > 0.05 * len(orig):
                why = tr("ge.why_built")
        edited = self.v_gl.edited
        if why is None and any(I.get("marker") in ("light", "glow") and I.get("kind") == "sdk" and (k in edited or I.get("deleted"))
                               for k, I in enumerate(scene)):
            why = tr("ge.why_lights")
        if why is None and any((I.get("marker") == "portal" and I.get("kind") == "sdk" and (k in edited or I.get("deleted")))
                               or I.get("sector_edit") for k, I in enumerate(scene)):
            why = tr("ge.why_sectors")
        if why is None and self._build_flag(ctx["node"]) is not None:
            why = tr("ge.why_saved")
        if why is None and any(I.get("placed") and not I.get("deleted") and I["placed"]["payload"].startswith("static:")
                               and "/mu/" not in I["placed"]["payload"].replace("\\", "/") for I in scene):
            why = tr("ge.why_new_static")
        if why is not None:
            self._build_level(why)
            return
        ai = True
        dlg = QProgressDialog(tr("ge.reading"), tr("ge.cancel"), 0, 100, self)
        dlg.setWindowTitle(tr("ge.button"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(420)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        state = {"p": (0, 1, tr("ge.reading")), "cancel": False}

        def cancel():
            if state.get("done"):          # closing the dialog at the end emits canceled too
                return
            state["cancel"] = True
            timer.stop()
            dlg.close()
            self._after_game = None            # a waiting Game switch does not happen
            self.statusBar().showMessage(tr("ge.cancelled"), 5000)
        dlg.canceled.connect(cancel)

        def prog(i, n, what):
            if state["cancel"]:
                raise _Cancelled()
            state["p"] = (i, n, what)

        def tick():
            i, n, what = state["p"]
            dlg.setLabelText(what)
            dlg.setValue(int(100 * i / max(1, n)))
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(150)

        def done(r):
            timer.stop()
            if state["cancel"]:
                return
            state["done"] = True
            dlg.close()
            if isinstance(r, Exception):
                QMessageBox.warning(self, tr("ge.button"), tr("exp.failed", e=r))
                self._exported(ctx["node"], False)
                return
            c = r["counts"]
            if r["statics_matched"] < r["statics_live"]:     # geometry the game's level does not have: a full build
                self._build_level(tr("ge.why_unmatched", n=r["statics_live"] - r["statics_matched"]))
                return
            note = tr("ge.what", s=c["static"], p=c["props"], o=c["spawn"])
            note += "".join("\n" + x for x in r["notes"])
            if not (r["edited"] or r["edit"].out or base.merged() or base.stale([level_dir], []) or r.get("spawn_removed") or
                    r.get("new_ways") or (r.get("patrols") or {}).get("set") or (r.get("patrols") or {}).get("drop") or
                    [I for I in self._placed_list() if I["placed"]["payload"].startswith("spawn")]):
                QMessageBox.information(self, tr("ge.button"), note + "\n\n" + tr("ge.nothing"))
                self._exported(ctx["node"], True)       # the game has it all already
                return
            ok = ExportDialog(self, self.vfs, {"node": twin}, r["instances"], r["edited"], r["edit"], placer=self,
                              note=note, base=base, removed_spawn=r.get("spawn_removed", ()),
                              ways=r.get("new_ways", ()), patrols=r.get("patrols")).exec()
            self._exported(ctx["node"], bool(ok))
        terrain = self._terrain_state()
        self._run_bg(lambda: game_export.prepare(read, level_dir, scene, prog, rebuild_ai=ai, terrain=terrain), done)

    def _reset_level(self):
        """The compiled level of this SDK scene back as the game has it: the files our exports wrote for it (and what
        they kept as .suu_base) are deleted from gamedata; all.spawn and game.graph too when an export wrote them -
        they hold every level, so other levels' exports go with them."""
        from ..core import export_base
        ctx = getattr(self, "_sdk_ctx", None)
        twin = self._twin(ctx["node"]) if ctx else None
        if twin is None or not self.vfs:
            return
        root = self._gamedata_root(twin.path)
        level_dir = twin.parent.path[len(root):] + "/"
        disk = export_base.disk_gamedata(self.vfs, root)
        if not disk or not os.path.isdir(disk):
            return
        man = export_base.Manifest(disk)
        names = set(man.files) | {"spawns/all.spawn", "game.graph"}
        files = []
        for rel in sorted(names):
            if not (rel.lower().startswith(level_dir.lower()) or rel in export_base.SHARED):
                continue
            p = man.full(rel)
            if rel in man.files or os.path.isfile(p + export_base.BASE_EXT):
                files += [x for x in (p, p + export_base.BASE_EXT) if os.path.isfile(x)]
        lvl = os.path.join(disk, *level_dir.strip("/").split("/"))
        if os.path.isdir(lvl):                       # lightmaps and the like written by a build
            for fn in os.listdir(lvl):
                p = os.path.join(lvl, fn)
                if os.path.isfile(p) and p not in files and (fn.lower().startswith("lmap#") or
                                                             fn.lower().endswith(export_base.BASE_EXT)):
                    rel = level_dir + fn
                    if rel in man.files or fn.lower().endswith(export_base.BASE_EXT):
                        files.append(p)
        if not files:
            QMessageBox.information(self, tr("rb.action"), tr("rb.nothing"))
            return
        has_base = any(f.endswith(export_base.BASE_EXT) for f in files)
        box = QMessageBox(QMessageBox.Icon.Question, tr("rb.action"), tr("rb.confirm", n=len(files), files="\n".join(
            os.path.relpath(f, disk) for f in files[:14]) + ("\n…" if len(files) > 14 else "")), parent=self)
        b_arc = box.addButton(tr("rb.archives"), QMessageBox.ButtonRole.AcceptRole)
        b_base = box.addButton(tr("rb.before"), QMessageBox.ButtonRole.AcceptRole) if has_base else None
        box.setEscapeButton(box.addButton(tr("ge.cancel"), QMessageBox.ButtonRole.RejectRole))
        box.setDefaultButton(b_arc)
        box.exec()
        if box.clickedButton() not in (b_arc, b_base) or box.clickedButton() is None:
            return
        keep_base = box.clickedButton() is b_base
        removed, failed = [], []
        for p in sorted(files, key=lambda x: x.endswith(export_base.BASE_EXT)):
            try:
                if keep_base and p.endswith(export_base.BASE_EXT):
                    os.replace(p, p[:-len(export_base.BASE_EXT)])     # what lay there before our first export
                elif os.path.isfile(p):
                    os.remove(p)
                removed.append(os.path.relpath(p, disk).replace(os.sep, "/"))
            except OSError as e:
                failed.append(f"{p}: {e}")
        man.after_write({}, [r for r in removed if not r.endswith(export_base.BASE_EXT)])
        msg = tr("rb.done", n=len(removed)) + ("\n\n" + "\n".join(failed) if failed else "")
        QMessageBox.information(self, tr("rb.action"), msg)
        if self.vfs.root.disk:                       # the game mounted again: its files changed under it
            self.open_path(self.vfs.root.disk)

    def _game_flag(self, node):
        """suu_game.flag next to the scene's parts: the scene was saved with changes that no export has taken to the
        game yet (removed when an export or build succeeds). -> its path or None"""
        n = self.vfs.find(node.path[:-len(".level")] + "/scene_object.part") if node is not None else None
        if n is None or not n.disk:
            return None
        p = os.path.join(os.path.dirname(n.disk), "suu_game.flag")
        return p if os.path.isfile(p) else None

    def _exported(self, node, ok):
        """An export or build of the scene ended: done -> its flags go and a waiting Game switch goes on."""
        after, self._after_game = getattr(self, "_after_game", None), None
        if not ok:
            return
        for f in (self._game_flag(node), self._build_flag(node)):
            if f:
                try:
                    os.remove(f)
                except OSError:
                    pass
        if after is not None:
            after()

    def _build_flag(self, node):
        """suu_build.flag next to the scene's parts: lamps, glows, portals or sectors were saved and the game's level
        has not been built with them yet. -> its path or None"""
        n = self.vfs.find(node.path[:-len(".level")] + "/scene_object.part") if node is not None else None
        if n is None or not n.disk:
            return None
        p = os.path.join(os.path.dirname(n.disk), "suu_build.flag")
        return p if os.path.isfile(p) else None

    def _build_level(self, why=""):
        """SDK scene -> a compiled level built anew by our xrLC (lightmaps, the AI grid around what changed), then the
        export dialog (or a folder, when the game has no compiled level of that name yet). The scene's unsaved changes
        are saved first: the builder reads its files. why: the line that says why "To the game" chose this."""
        from ..core import xrlc
        ctx = getattr(self, "_sdk_ctx", None)
        if ctx is None:
            return
        node = ctx["node"]
        raw = self._raw_root(node.path)
        game = (raw[:-len("rawdata/")] if raw.lower().endswith("rawdata/") else "") + "gamedata/"
        name = node.name[:-len(".level")]
        level_rel = node.path[len(raw):]
        level_dir = f"levels/{name}/"
        read_raw, _l1 = self._vfs_io(raw)
        read_game, _l2 = self._vfs_io(game)
        if self.v_gl.edited:                 # the builder reads the scene's files: unsaved changes are saved first
            self._save_sdk_scene()
            if self.v_gl.edited:
                return
            read_raw, _l1 = self._vfs_io(raw)
        twin0 = self._twin(node)
        lightmaps, with_ai = True, twin0 is not None
        scene = self.v_gl.instances()
        terrain_state = self._terrain_state()
        dlg = QProgressDialog(tr("xb.working"), tr("ge.cancel"), 0, 1000, self)
        dlg.setWindowTitle(tr("xb.action"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(460)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        state = {"p": (0, 1, ""), "t": time.time(), "cancel": False}

        def cancel():
            if state.get("done"):          # closing the dialog at the end emits canceled too
                return
            state["cancel"] = True
            timer.stop()
            dlg.close()
            self._after_game = None            # a waiting Game switch does not happen
            self.statusBar().showMessage(tr("ge.cancelled"), 5000)
        dlg.canceled.connect(cancel)

        def prog(i, n, what):
            if state["cancel"]:
                raise _Cancelled()
            state["p"] = (i, n, what)

        def tick():
            i, n, what = state["p"]
            dlg.setLabelText(tr("xb.stage", what=tr("xb." + what), t=int(time.time() - state["t"])))
            dlg.setValue(int(1000 * i / max(1, n)))
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(250)

        def done(r):
            timer.stop()
            if state["cancel"]:
                return
            state["done"] = True
            dlg.close()
            if isinstance(r, Exception):
                QMessageBox.warning(self, tr("xb.action"), tr("exp.failed", e=r))
                self._after_game = None
                return
            files, rep = r
            note = (why + "\n" if why else "") + tr("xb.report", t=rep["static_tris"], v=rep["visuals"],
                                                     p=rep["props"], c=rep["collision_faces"], s=rep["sectors"])
            if rep["missing"]:
                note += "\n" + tr("prop.missing") + f": {len(rep['missing'])}"
            if rep.get("ai") and rep["ai"].get("cells"):
                note += "\n" + tr("ge.ai_done", c=rep["ai"]["cells"], m=rep["ai"]["made"], u=rep["ai"].get("unchanged", 0))
            tm, q = rep.get("timing") or {}, rep.get("quality") or {}
            if tm:
                note += "\n" + tr("xb.timing", t=tm.get("total", 0), lm=tm.get("lightmaps", 0), mu=tm.get("props", 0),
                                   j=q.get("lm_jitter", "?"), h=q.get("hemi_quality", "?"), s=q.get("sun_quality", "?"),
                                   r=q.get("rays", "?"), n=q.get("threads", "?"))
                if q.get("rays") == "python":
                    note += "\n" + tr("xb.slow_rays")
            lm = rep.get("lightmaps") or {}
            if lm.get("pages") or rep.get("implicit_visuals"):
                note += "\n" + tr("xb.lm_report", pages=lm.get("pages", 0), charts=lm.get("charts", 0),
                                   ppm=lm.get("ppm", 0), v=lm.get("vertex_lit_faces", 0), i=rep.get("implicit_visuals", 0))
            twin = self._twin(node)
            if twin is not None:
                from .export_dialog import ExportDialog
                from ..core import export_base
                groot = self._gamedata_root(twin.path)
                base = export_base.LevelBase(self.vfs, groot, export_base.disk_gamedata(self.vfs, groot), level_dir)
                ok = ExportDialog(self, self.vfs, {"node": twin}, rep.get("spawn_instances", []),
                                  rep.get("spawn_edited", set()), _Built(files), note=note, base=base, placer=self,
                                  removed_spawn=rep.get("spawn_removed", ()), ways=rep.get("new_ways", ()),
                                  patrols=rep.get("patrols")).exec()
                self._exported(node, bool(ok))
                return
            self._after_game = None            # no level of the game to switch to
            d = QFileDialog.getExistingDirectory(self, tr("exp.target"))
            if not d:
                return
            out_paths = []
            for rel, data in files.items():
                p = os.path.join(d, *rel.split("/"))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(data)
                out_paths.append(p)
            self._refresh_written(out_paths)
            QMessageBox.information(self, tr("xb.action"), note + "\n\n" + d)
        read_base = None
        if twin0 is not None:
            try:
                from ..core import export_base as _eb
                _groot = self._gamedata_root(twin0.path)
                read_base = _eb.Base(self.vfs, _groot, _eb.disk_gamedata(self.vfs, _groot)).read
            except Exception:  # noqa: BLE001 - no base: the build reads the level as it is now
                read_base = None

        def job():
            files, rep = xrlc.build(read_raw, read_game, level_rel, level_dir, prog, lightmaps, read_base=read_base)
            rep["spawn_removed"] = []
            if with_ai:                      # what moved, compared with the game's own level; the grid on the new cform
                from ..core import cform as cf_mod, export_base, raycast
                from . import game_export
                groot = self._gamedata_root(twin0.path)
                base = export_base.LevelBase(self.vfs, groot, export_base.disk_gamedata(self.vfs, groot), level_dir)
                r = game_export.prepare(base.read, level_dir, scene, lambda i, n, w: prog(6, 7, "ai"), rebuild_ai=False,
                                        terrain=terrain_state)
                edit = r["edit"]
                edit._load_cform()
                edit._load_ai()
                cf = cf_mod.parse(files[level_dir + "level.cform"])
                edit.mesh_before_ai = edit.mesh
                edit.cf = cf
                edit.mesh = raycast.Mesh(cf[1], cf[2][:, :3])
                prog(6, 7, "ai")
                edit.ai_grid()
                for k, v in edit.out.items():
                    if k.endswith(("level.ai", "level.gct", "level.spawn", "level.details")) or k in ("game.graph", "spawns/all.spawn"):
                        files[k] = v
                rep["ai"] = edit.report.get("ai")
                rep["spawn_removed"] = r.get("spawn_removed", [])
                rep["new_ways"] = r.get("new_ways", [])
                rep["patrols"] = r.get("patrols")
                rep["spawn_instances"] = r["instances"]      # spawn objects moved in the scene go along
                rep["spawn_edited"] = {k for k in r["edited"] if r["instances"][k].get("kind") == "spawn"}
            return files, rep
        self._run_bg(job, done)

    # ---- recomputation of an edited level (collision, AI grid, graph, light) in a worker thread
    def _edit_state(self):
        from ..core import level_edit
        ctx = self._level_ctx
        if ctx is None:
            return None
        if self._level_edit is None:
            node = ctx["node"]
            root = self._gamedata_root(node.path)
            rel_dir = node.parent.path[len(root):] + "/"
            vfs = self.vfs

            def read(rel):
                n = vfs.find(root + rel)
                return n.read() if n is not None and not n.is_dir else None
            self._level_edit = level_edit.LevelEdit(read, rel_dir, self.v_gl.instances(), ctx.get("sun"))
        return self._level_edit

    # ---- layers over the level: AI grid and collision, from the files or from the last recomputation
    def _run_bg(self, fn, done):
        """fn() in a worker thread, done(result or exception) back in the GUI thread."""
        import threading
        box = {}

        def run():
            try:
                box["r"] = fn()
            except Exception as e:  # noqa: BLE001
                box["r"] = e
        th = threading.Thread(target=run, daemon=True)
        timer = QTimer(self)

        def poll():
            if "r" in box:
                timer.stop()
                timer.deleteLater()
                done(box["r"])
        timer.timeout.connect(poll)
        timer.start(100)
        th.start()

    @staticmethod
    def _overlay_data(ed, key):
        from ..core import ai_rebuild
        if key == "cform":
            ed._load_cform()
            _ver, v, f, _st = ed.cf
            return v.copy(), f[:, :3].copy()
        ai = ed._load_ai()
        pos = ai.positions().copy()
        openness = ai_rebuild.unpack_cover(ai.covers[0]).mean(1)[:, None]
        col = np.float32([0.25, 0.45, 1.0]) * (1 - openness) + np.float32([0.3, 1.0, 0.4]) * openness
        new = getattr(ed, "last_new_ids", None)
        if new is not None and len(new):
            col[np.asarray(new)] = (1.0, 0.6, 0.1)            # made by the last recomputation
        return pos, col.astype(np.float32)

    def _overlay_requested(self, key, on):
        if not on or self.v_gl is None:
            return
        sctx = getattr(self, "_sdk_ctx", None)
        if sctx is not None:            # an SDK scene: the AI map from its part (collision is built by xrLC)
            view = self.v_gl
            node = self.vfs.find(sctx["node"].path[:-len(".level")] + "/ai_map.part")
            if key != "ai" or node is None:
                self.statusBar().showMessage(tr("view.no_layer"), 8000)
                view.view_actions[key].setChecked(False)
                return

            def load():
                from ..core import sdk_scene
                pos = sdk_scene.read_ai_part(node.read())
                return pos, np.tile(np.float32([0.3, 1.0, 0.4]), (len(pos), 1))

            def done(r):
                if isinstance(r, Exception):
                    self.statusBar().showMessage(tr("view.error", e=r), 10000)
                    view.view_actions[key].setChecked(False)
                    return
                view.set_overlay(key, r)
            self._run_bg(load, done)
            return
        ed = self._edit_state()
        if ed is None:
            return
        self.statusBar().showMessage(tr("view.layer_loading", what=tr("view." + key)))
        view = self.v_gl

        loading = tr("view.layer_loading", what=tr("view." + key))

        def done(r):
            if self.statusBar().currentMessage() == loading:
                self.statusBar().clearMessage()
            if isinstance(r, Exception):
                self.statusBar().showMessage(tr("view.error", e=r), 10000)
                view.view_actions[key].setChecked(False)
                return
            if self._level_edit is ed:
                view.set_overlay(key, r)
        self._run_bg(lambda: self._overlay_data(ed, key), done)

    def _refresh_overlays(self):
        g = self.v_gl
        for key, on in g.show_overlay.items():
            if on or key in g.overlays:
                g.overlays.pop(key, None)
                if on:
                    self._overlay_requested(key, True)

    def _recompute_state(self):
        ed = self._level_edit
        g = self.v_gl
        if g is None:
            return
        if ed is None:
            g.set_recompute_state({})
            return
        cf = bool(ed.moved_props("cf_matrix"))
        ai = cf or bool(ed.ai_rects)
        g.set_recompute_state({"collision": cf if ed.done["collision"] else True,
                               "ai": ai if ed.done["ai"] else True,
                               "graph": (ai or bool(ed.moved_objects("graph_matrix"))) if ed.done["graph"] else True,
                               "light": bool(ed.moved_props("light_matrix")) if ed.done["light"] else True})

    def _recompute(self, key):
        import threading
        if self._rc_job is not None:
            return
        ed = self._edit_state()
        if ed is None:
            return
        steps = {"collision": ["collision"], "ai": ["ai"], "graph": ["graph"], "light": ["light"],
                 "all": ["collision", "ai", "light"]}[key]
        job = {"steps": steps, "step": "", "i": 0, "n": 0, "error": None, "done": False, "reports": {}}
        dlg = QProgressDialog(tr("rc.running", what=tr("rc." + steps[0])), None, 0, 0, self)
        dlg.setWindowTitle(tr("rc.title_dlg"))
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setAutoClose(False)
        dlg.show()

        def run():
            try:
                for st in steps:
                    job["step"], job["i"], job["n"] = st, 0, 0

                    def prog(i, n=0):
                        job["i"], job["n"] = i, n
                    fn = {"collision": ed.collision, "ai": ed.ai_grid, "graph": ed.graph, "light": ed.light}[st]
                    job["reports"][st] = fn(prog)
            except Exception as e:  # noqa: BLE001 - shown to the user
                import traceback
                job["error"] = f"{e}\n\n{traceback.format_exc(limit=3)}"
            job["done"] = True
        th = threading.Thread(target=run, daemon=True)
        timer = QTimer(self)
        self._rc_job = (job, dlg, timer)

        def poll():
            if job["step"]:
                dlg.setLabelText(tr("rc.running", what=tr("rc." + job["step"])))
                if job["n"]:
                    dlg.setMaximum(job["n"])
                    dlg.setValue(job["i"])
            if not job["done"]:
                return
            timer.stop()
            dlg.close()
            self._rc_job = None
            if job["error"]:
                QMessageBox.warning(self, tr("rc.title_dlg"), tr("rc.failed", e=job["error"]))
            if "light" in job["reports"]:
                for k, I in enumerate(self.v_gl.instances()):
                    if "c_scale_new" in I:
                        self.v_gl.set_light(k, I["c_scale_new"], I["c_bias_new"])
            self.statusBar().showMessage(self._rc_summary(job["reports"]), 15000)
            self._recompute_state()
            self._refresh_overlays()
        timer.timeout.connect(poll)
        timer.start(100)
        th.start()

    @staticmethod
    def _rc_summary(rep):
        parts = []
        if "collision" in rep:
            r = rep["collision"]
            parts.append(tr("rc.sum_collision", p=r["props"], f=r["faces"]))
        if "ai" in rep:
            r = rep["ai"]
            parts.append(tr("rc.sum_ai", d=r.get("dropped", 0), m=r.get("made", 0)))
        if "graph" in rep or "ai" in rep:
            parts.append(tr("rc.sum_graph"))
        if "light" in rep:
            parts.append(tr("rc.sum_light", p=rep["light"]["props"]))
        return " · ".join(parts)

    def _xr2_index(self, root):
        """File names of all models under <root>exported/models (for project paths that moved), once per mount."""
        from ..core import xr2
        cache = self.vfs.__dict__.setdefault("_xr2_index", {})
        if root not in cache:
            base = self.vfs.find(root + "exported/models")
            rels = [rel for _n, rel in base.walk_files()] if base is not None and base.is_dir else []
            cache[root] = xr2.model_index(rels)
        return cache[root]

    # ---- SDK scenes (rawdata) and the switch between a compiled level and its decompiled scene
    @staticmethod
    def _raw_root(path):
        """'rawdata/levels/x.level' -> 'rawdata/'"""
        i = path.lower().rfind("levels/")
        return path[:i] if i >= 0 else ""

    def _load_sdk_level(self, node, stage):
        from ..core import sdk_scene
        root = self._raw_root(node.path)
        vfs = self.vfs

        def read_raw(rel):
            n = vfs.find(root + rel)
            return n.read() if n is not None and not n.is_dir else None
        stage(0, 3, tr("load.reading", name=node.name))
        game = (root[:-len("rawdata/")] if root.lower().endswith("rawdata/") else "") + "gamedata/"
        models, budget = {}, [self.SPAWN_TRIS]

        def spawn_model(strings):
            """A spawn object's model (meshes/<name>.ogf of the game next to rawdata), within the triangle budget."""
            from ..core import ogf
            for s_ in strings:
                v = s_.strip().replace("\\", "/").lower()
                v = v[7:] if v.startswith("meshes/") else v
                v = v[:-4] if v.endswith(".ogf") else v
                if not v or " " in v or "=" in v or "/" not in v:
                    continue
                if v not in models:
                    n = vfs.find(game + "meshes/" + v + ".ogf")
                    m = None
                    if n is not None and not n.is_dir and len(models) < self.SPAWN_MODELS:
                        try:
                            m = ogf.parse(n.read())["meshes"]
                        except Exception:  # noqa: BLE001 - a box then
                            m = None
                    models[v] = m
                m = models[v]
                if m:
                    t = sum(len(x["idx"]) for x in m)
                    if t > budget[0]:
                        return None
                    budget[0] -= t
                    return v, m
            return None
        r = sdk_scene.load(read_raw, node.path[len(root):], lambda i, n: stage(1, 3, tr("load.models", i=i, n=n)),
                           spawn_model)
        if any(I.get("zone") for I in r["instances"]):   # zones: power and artefact count from the game's packets
            try:
                from ..core import spawn as spawn_mod, spawn_schema, zones as zones_mod
                n_all = vfs.find(game + "spawns/all.spawn")
                if n_all is not None and not n_all.is_dir:
                    data_all = n_all.read()
                    by = {o["name"]: o for o in spawn_mod.all_spawn(data_all)}
                    for I in r["instances"]:
                        o = by.get(I.get("name")) if I.get("zone") else None
                        if o is None:
                            continue
                        try:
                            _c, _v, _sh, ex = spawn_schema.classify(data_all, o["start"], o["end"], o["section"])
                        except spawn_schema.Fail:
                            continue
                        I["zone_props"] = zones_mod.info(ex)
                        I["zone_props"]["cls"] = _c
                        # the scene's own values (spawn.part) are what the inspector shows
                        zp, spd = I["zone_props"], I.get("spawndata") or {}
                        for key, ix, cast in (("power", "power_i", float), ("count", "count_i", int)):
                            try:
                                if ix in zp and f"{zp[ix] + 1:06d}" in spd:
                                    zp[key] = cast(float(spd[f"{zp[ix] + 1:06d}"]))
                            except ValueError:
                                pass
            except Exception:  # noqa: BLE001 - the zone is still drawn and moved
                pass
        if any(I.get("zone") == "anomal_zone" for I in r["instances"]):   # CS / CoP anomaly zones: layers, members
            try:
                from ..core import anomal_zone

                def read_config(rel):
                    n = vfs.find(game + "configs/" + rel) or vfs.find(game + "config/" + rel)
                    return n.read().decode("cp1251", "replace") if n is not None and not n.is_dir else None
                for I in r["instances"]:
                    if I.get("zone") == "anomal_zone":
                        I["az"] = anomal_zone.load(I.get("custom", ""), read_config)
            except Exception:  # noqa: BLE001
                pass
        if any(I.get("zone") for I in r["instances"]):   # zones play their idle effect (the game's config)
            try:
                from ..core import game_config

                def read_game(rel):
                    n = vfs.find(game + rel)
                    return n.read() if n is not None and not n.is_dir else None
                cfg = getattr(self, "_zone_cfg", {}).get(game)
                if cfg is None:
                    cfg = game_config.load(read_game)
                    self.__dict__.setdefault("_zone_cfg", {})[game] = cfg
                for I in r["instances"]:
                    if I.get("zone") and I.get("group"):
                        ps = (cfg.get(I["group"], "idle_particles") or "").strip().strip('"')
                        if ps:
                            I["ps_ref"] = ps
            except Exception:  # noqa: BLE001 - only the look
                pass
        stage(2, 3, tr("load.vertices"))
        game_root = root[:-len("rawdata/")] if root.lower().endswith("rawdata/") else ""
        res = self._resolver(node, [game_root + "gamedata/textures/"])
        try:                     # terrain layers and detail textures, as on the compiled level (not one blurry texture)
            twin = self._twin(node)
            self._level_materials(twin if twin is not None else node, r["meshes"], res)
        except Exception:  # noqa: BLE001 - only the look
            pass
        r["prep"] = GLView.prepare_scene(r["meshes"], r["instances"])
        res.prefetch(sorted({t for c in r["prep"]["cpu"] for t in c["tex"] if t}))
        return {"kind": "sdklevel", "r": r, "res": res, "node": node}

    def eventFilter(self, obj, ev):
        """Application-wide: the scene's history is armed at the first press over a loaded scene, and Ctrl+Z /
        Ctrl+Y (Ctrl+Shift+Z) go to it from any window or panel - except a text field, which keeps its own undo."""
        from PyQt6.QtCore import QEvent
        t = ev.type()
        if t in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride):
            g = getattr(self, "v_gl", None)
            if g is not None:
                g.history.arm()
                if t in (QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride) and self._history_key(ev):
                    from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QPlainTextEdit, QTextEdit
                    fw = QApplication.focusWidget()
                    if not isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)) and g.instances():
                        if t == QEvent.Type.ShortcutOverride:
                            ev.accept()               # ours, not a menu's
                            return True
                        if self._history_key(ev) == "redo":
                            g.redo_last()
                        else:
                            g.undo_last()
                        return True
        return super().eventFilter(obj, ev)

    @staticmethod
    def _history_key(ev):
        from PyQt6.QtCore import Qt as _Qt
        m = ev.modifiers()
        if not m & _Qt.KeyboardModifier.ControlModifier:
            return None
        k = ev.key()
        if k == _Qt.Key.Key_Z:
            return "redo" if m & _Qt.KeyboardModifier.ShiftModifier else "undo"
        if k == _Qt.Key.Key_Y:
            return "redo"
        # Cyrillic layouts: the same keys (Я / Н) by their native scan codes
        sc = ev.nativeScanCode() if hasattr(ev, "nativeScanCode") else 0
        if sc == 44:
            return "redo" if m & _Qt.KeyboardModifier.ShiftModifier else "undo"
        if sc == 21:
            return "redo"
        return None

    def _lamps_to_spawn(self, inst):
        """A lamp of the level (chunk 6) is drawn in the game by its hanging lamp spawn object (lights_hanging_lamp,
        within 1.5 m): a colour, brightness or range changed on the light goes to that object's packet too, else
        the game shows the old light."""
        from ..core import spawner as sp_
        lamps = [(k, I) for k, I in enumerate(inst) if I.get("marker") == "light" and I.get("light_edit")
                 and k in self.v_gl.edited and not I.get("deleted")]
        if not lamps:
            return
        hang = [(k, I) for k, I in enumerate(inst) if I.get("marker") == "spawn" and not I.get("deleted")
                and "lamp" in str(I.get("group") or I.get("section_name") or I.get("name") or "").lower()]
        for _k, L in lamps:
            le = {key: L["light_edit"][key] for key in ("color", "brightness", "range") if key in L["light_edit"]}
            if not le:
                continue
            p = np.asarray(L.get("matrix0", L["matrix"]), np.float64)[3, :3]
            for j, H in hang:
                q = np.asarray(H.get("matrix0", H["matrix"]), np.float64)[3, :3]
                if np.linalg.norm(q - p) > 1.5:
                    continue
                self._spawn_info(H)
                pr = H.get("spawn_props") or {}
                if "lamp" not in pr:
                    continue
                H.setdefault("spawn_edit", {})["lamp"] = sp_.lamp_from_light(pr["lamp"], L.get("light") or {}, le)
                self.v_gl.edited.add(j)

    def _save_sdk_scene(self):
        """Moved objects of an SDK scene -> their part files (scene_object, light, glow, way, spawn), and the objects
        placed from the spawner and the library appended to spawn.part / scene_object.part; in place on disk (a .bak
        is kept) or, when the scene is not writable, into a chosen folder."""
        from ..core import sdk_scene
        node = self._sdk_ctx["node"]
        inst = self.v_gl.instances()
        self._lamps_to_spawn(inst)
        edited = {k for k in self.v_gl.edited if not inst[k].get("placed") or inst[k]["placed"].get("saved")}
        gone = [k for k in edited if inst[k].get("deleted") and not inst[k].get("placed") and not inst[k].get("gone")]
        edited -= set(gone)
        names = sorted({inst[k].get("part", "scene_object.part") for k in list(edited) + gone if inst[k].get("kind") == "sdk"})
        ways_dirty = any(I.get("way_info") is not None and (I["way_info"].get("dirty") or I["way_info"].get("section") is None)
                         for I in inst)
        if ways_dirty and "way.part" not in names:
            names.append("way.part")
        new_marks = [k for k, I in enumerate(inst) if I.get("kind") == "sdk" and I.get("section") is None and not I.get("deleted")
                     and (I.get("marker") in ("light", "glow") or (I.get("marker") == "spawn" and I.get("spawndata")))]
        for k in new_marks:
            if inst[k]["part"] not in names:
                names.append(inst[k]["part"])
        base = node.path[:-len(".level")] + "/"

        def original(part_name):
            n = self.vfs.find(base + part_name)
            return n.read().decode("cp1251", "replace") if n is not None and not n.is_dir else ""
        remaps = {}
        texts = {}
        ways_placed = []
        new_sects = {}
        portals_placed = []
        if any(I.get("marker") == "portal" and (k in edited or I.get("deleted") or I.get("section") is None)
               for k, I in enumerate(inst)) or "portal.part" in names:
            texts["portal.part"], portals_placed = sdk_scene.save_portals(original("portal.part"), inst)
        new_secs = list(getattr(self.v_gl, "new_sectors", []))
        if any(I.get("sector_edit") for I in inst) or new_secs:
            texts["sector.part"] = sdk_scene.save_sectors(original("sector.part"), inst, new_secs)
        build_needed = any((I.get("marker") in ("light", "glow", "portal") and (k in edited or I.get("deleted")))
                           or I.get("sector_edit") for k, I in enumerate(inst))
        for p in names:
            if p in ("portal.part", "sector.part"):
                continue
            if p == "way.part":                  # ways: the changed ones written again from their points
                texts[p], ways_placed = sdk_scene.save_ways(original(p), inst, edited | set(gone))
                continue
            in_p = [k for k in gone if inst[k].get("part", "scene_object.part") == p and inst[k].get("section")]
            dels = {inst[k]["section"] for k in in_p}
            remaps[p] = {}
            texts[p] = sdk_scene.save_part(original(p), inst, {k for k in edited if inst[k].get("section")}, p,
                                           deleted=dels, remap=remaps[p]).decode("cp1251", "replace")
            mine = [k for k in new_marks if inst[k]["part"] == p]
            if mine:                             # lamps and glows made here: appended
                from ..core import decompile_parts as dp, sdk as sdk_, spawner as sp_
                have = sdk_.parse_ltx(texts[p]) if texts[p] else {}
                n0 = len([s_ for s_ in have if s_.startswith("object_") and s_.count("_") == 1])
                new_t = []
                for j, k in enumerate(mine):
                    I = inst[k]
                    L_ = sdk_.Ltx()
                    sect = f"object_{n0 + j}"
                    pos = np.asarray(I["matrix"], np.float64)[3, :3]
                    if I["marker"] == "spawn":     # a graph point made here: its section and spawn data
                        from ..core.xform import decompose as _dec
                        _p, hpb_, _s = _dec(I["matrix"])
                        for key, val in (("clsid", 6), ("co_flags", 0), ("name", I["name"]), ("position", sdk_.fvec(pos)),
                                         ("rotation", sdk_.fvec((hpb_[1], hpb_[0], hpb_[2]))), ("scale", "1.000000,1.000000,1.000000"),
                                         ("version", 24), ("type", 0)):
                            L_.w(sect, key, val)
                        spd = dict(I["spawndata"])
                        spd["000006"] = sdk_.fvec(pos)
                        for key, val in spd.items():
                            L_.w(sect + "_spawndata", key, val)
                    elif I["marker"] == "light":
                        lt = dict(I.get("light") or {})
                        lt.update(I.get("light_edit") or {})
                        col = [float(x) for x in str(lt.get("color", "1,1,1,1")).split(",")][:3]
                        st = lt.get("static", True)
                        dp.light_object(L_, sect, I["name"], pos, color=col, brightness=float(lt.get("brightness", 1)),
                                        rng=float(lt.get("range", 8)), flags=3 if st else 2)
                    else:
                        dp.glow_object(L_, sect, I["name"], pos, float(I.get("glow_radius", 1.0)),
                                       I.get("glow_shader", "effects\\glow"), I.get("glow_texture", ""))
                    new_t.append(L_.text())
                    new_sects[k] = sect
                texts[p] = sp_.append_spawn_part(texts[p], new_t)
        new, done = self.placed_sdk_texts({p: texts.get(p, original(p)) for p in ("spawn.part", "scene_object.part",
                                                                                  "way.part")})
        texts.update(new)
        where = self.vfs.find(base + "scene_object.part")
        target_dir = None
        saved = []
        for part_name, text in texts.items():
            part = self.vfs.find(base + part_name)
            ref = part if part is not None else where
            path = None
            if ref is not None and ref.disk and ref.archive is None and os.access(os.path.dirname(ref.disk), os.W_OK):
                path = os.path.join(os.path.dirname(ref.disk), part_name)
            if path is None:
                if target_dir is None:
                    target_dir = QFileDialog.getExistingDirectory(self, tr("sdk.save"))
                    if not target_dir:
                        return
                path = os.path.join(target_dir, part_name)
            try:
                if os.path.isfile(path) and not os.path.exists(path + ".bak"):
                    shutil.copy2(path, path + ".bak")
                with open(path, "wb") as f:
                    f.write(text.encode("cp1251", "replace"))
                saved.append(path)
            except OSError as e:
                QMessageBox.warning(self, tr("sdk.save"), tr("exp.failed", e=e))
                return
        try:
            sculpted = self._save_sculpt(inst)
            if sculpted:
                saved += sculpted
                build_needed = True
        except OSError as e:
            QMessageBox.warning(self, tr("sdk.save"), tr("exp.failed", e=e))
        try:
            p_ai = self._save_ai_brushes()
            if p_ai:
                saved.append(p_ai)
        except OSError as e:
            QMessageBox.warning(self, tr("sdk.save"), tr("exp.failed", e=e))
        self.placed_saved(done)
        for k in gone:                       # their sections are gone from the parts; they stay deleted in the scene
            inst[k]["gone"] = True
        sdk_scene.after_ways_saved(inst, ways_placed)
        for I, sect, nm in portals_placed:
            I["section"], I["name"] = sect, nm
        for I in inst:                       # objects moved to another sector: their items say so now
            if I.get("sector_edit"):
                I["sectors"] = [I.pop("sector_edit")]
                I["sector_items"] = [(m, I["sectors"][0]) for m, _s in I.get("sector_items") or []]
        self.v_gl.new_sectors = []
        if saved:                            # changes the game has not got yet (the Game switch offers to build)
            try:
                with open(os.path.join(os.path.dirname(saved[0]), "suu_game.flag"), "w") as f:
                    f.write("1")
            except OSError:
                pass
        if build_needed:                     # lamps, glows, portals, sectors: the next "To the game" builds the level
            try:
                with open(os.path.join(os.path.dirname(saved[0]) if saved else "", "suu_build.flag"), "w") as f:
                    f.write("1")
            except OSError:
                pass
        for k, sect in new_sects.items():
            inst[k]["section"] = sect
        for I in inst:                       # the others were numbered again after a deletion
            rm = remaps.get(I.get("part", "scene_object.part")) if I.get("kind") == "sdk" else None
            if rm and I.get("section") in rm and not I.get("gone"):
                I["section"] = rm[I["section"]]
        if any(p == "spawn.part" for p in texts) and where is not None and where.disk:
            self._rescan_disk(os.path.dirname(where.disk))
        for I in inst:
            I["matrix0"] = I["matrix"].copy()
        self.v_gl.edited.clear()
        self.v_gl.update_export_btn()
        self.statusBar().showMessage(tr("sdk.saved", path=", ".join(saved)), 10000)

    def _twin(self, node):
        """The other form of a level: compiled gamedata/levels/x/level <-> rawdata/levels/x.level (or None)."""
        p = node.path
        low = p.lower()
        if low.endswith(".level"):
            root = self._raw_root(p)
            name = p[len(root) + len("levels/"):-len(".level")]
            game = root[:-len("rawdata/")] if root.lower().endswith("rawdata/") else ""
            n = self.vfs.find(f"{game}gamedata/levels/{name}/level")
        else:
            i = low.rfind("levels/")
            if i < 0 or node.parent is None:
                return None
            name = node.parent.name
            base = p[:i]
            game = base[:-len("gamedata/")] if base.lower().endswith("gamedata/") else base
            n = self.vfs.find(f"{game}rawdata/levels/{name}.level")
        return n if n is not None and not n.is_dir else None

    def _source_switch(self, node, current):
        src = self._foreign_source(node) if current == "sdk" else None
        if src is not None:                 # a scene from Metro / Survarium: Game is that game's own view
            self.v_gl.set_source_choice("sdk", True, lambda: self._foreign_back(src))
            return
        twin = self._twin(node)
        self.v_gl.set_source_choice(current, twin is not None,
                                    lambda: self._switch_source(twin, node if current == "compiled" else None))

    def _switch_source(self, twin, level_node=None):
        """Game <-> Editor: the same world, so the cameras stay where they are. Going to the editor of a level that
        has no SDK scene yet makes it first (decompiled into rawdata), then opens it."""
        if twin is None:
            if level_node is not None:
                self._decompile_level(level_node, open_after=True)
            return
        ctx = getattr(self, "_sdk_ctx", None)
        if ctx is not None and self.v_gl._source_current == "sdk":
            # Editor -> Game: the scene saved without asking; changes the game has not got yet -> build them now?
            if self.v_gl.edited or [I for I in self._placed_list() if not I["placed"].get("saved")]:
                self._save_sdk_scene()
                if self.v_gl.edited:
                    return
            if self._game_flag(ctx["node"]) or self._build_flag(ctx["node"]):
                box = QMessageBox(QMessageBox.Icon.Question, tr("sw.title"), tr("sw.pending"), parent=self)
                b_go = box.addButton(tr("sw.compile"), QMessageBox.ButtonRole.AcceptRole)
                b_no = box.addButton(tr("sw.skip"), QMessageBox.ButtonRole.DestructiveRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(b_go)
                box.exec()
                if box.clickedButton() is b_go:
                    self._after_game = lambda: self._switch_source(twin)
                    self._export_sdk_to_game()
                    return
                if box.clickedButton() is not b_no:
                    return
        self._after_game = None
        self._carry_state = self.v_gl.view_state()
        # always loaded again, from the tree as it is now: the item may already be the selected one (then choosing
        # it changes nothing), and a build may have just written the files (the node is looked up afresh)
        fresh = self.vfs.find(twin.path) if self.vfs is not None else None
        fresh = fresh if fresh is not None and not fresh.is_dir else twin
        self._reveal(fresh.path)
        self._sel_timer.stop()                   # the selection change (if any) does not load it a second time
        self._preview(fresh)

    def _decompile_level(self, node=None, open_after=False):
        """Compiled level -> SDK scene in rawdata next to gamedata (or a folder the user picks). open_after: then
        show it (the Editor switch); a scene that is already there is overwritten only after asking."""
        from ..core import decompile
        node = node or (self._level_ctx or {}).get("node")
        if node is None:
            return
        if not open_after and self._twin(node) is not None:
            if QMessageBox.question(self, tr("dc.title"), tr("dc.overwrite")) != QMessageBox.StandardButton.Yes:
                return
        i = node.path.lower().rfind("levels/")
        groot = node.path[:i]
        level_dir = node.path[i:].rsplit("/", 1)[0] + "/"
        game_disk = None
        gnode = self.vfs.find(groot.rstrip("/")) if groot else None
        if gnode is not None and gnode.disk:
            game_disk = os.path.dirname(gnode.disk.rstrip("/\\"))
        elif self.vfs and os.path.isdir(self.vfs.source):
            game_disk = self.vfs.source
        out = os.path.join(game_disk, "rawdata") if game_disk else ""
        if not out or not os.access(game_disk, os.W_OK):
            out = QFileDialog.getExistingDirectory(self, tr("dc.pick"), self.settings.value("export_dir", ""))
            if not out:
                return
        vfs = self.vfs

        def read(rel):
            n = vfs.find(groot + rel)
            return n.read() if n is not None and not n.is_dir else None
        dlg = QProgressDialog(tr("dc.running"), tr("unpack.cancel"), 0, 600, self)
        dlg.setWindowTitle(tr("dc.title"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.show()
        state = {"t0": time.monotonic()}
        self._bg_cancel = state                       # closing the window stops the job too

        def prog(i, n, what):
            if state.get("cancel"):
                raise decompile.Cancelled()
            state["p"] = (i, n, what)

        def cancel():
            if state.get("done"):          # closing the dialog at the end emits canceled too
                return
            state["cancel"] = True
            dlg.setLabelText(tr("dc.cancelling"))
        dlg.canceled.connect(cancel)

        def tick():
            if "p" in state and not state.get("cancel"):
                i, n, what = state["p"]
                dlg.setMaximum(n * 100)
                dlg.setValue(int(i * 100))
                secs = int(time.monotonic() - state["t0"])
                dlg.setLabelText(tr("dc.running") + "\n" + tr("dc.step_" + what) + f"  ·  {secs // 60}:{secs % 60:02d}")
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(150)

        def done(r):
            timer.stop()
            dlg.close()
            self._bg_cancel = None
            if isinstance(r, decompile.Cancelled):
                self.statusBar().showMessage(tr("dc.cancelled"), 8000)
                return
            if isinstance(r, Exception):
                QMessageBox.warning(self, tr("dc.title"), tr("dc.failed", e=r))
                return
            self._rescan_disk(out)
            unk = r.get("spawn_unknown") or {}
            if open_after:                    # the Editor switch: straight into the scene, the report in the status bar
                twin = self._twin(node)
                self.statusBar().showMessage(tr("dc.made", path=out), 15000)
                if unk:
                    QMessageBox.information(self, tr("dc.title"), tr("dc.spawn_unknown", n=sum(unk.values()),
                                            list=", ".join(f"{k} ×{v}" for k, v in sorted(unk.items(), key=lambda x: -x[1])[:8])))
                if twin is not None:
                    self._switch_source(twin)
                else:
                    QMessageBox.warning(self, tr("dc.title"), tr("dc.not_found", path=out))
                return
            msg = tr("dc.done", path=out, s=r["sectors"], m=r["mu_models"], p=r["mu_placed"], c=r["collision_only"])
            msg += "\n" + tr("dc.parts", l=r.get("lights", 0), g=r.get("glows", 0), pt=r.get("portals", 0),
                              w=r.get("ways", 0), sp=r.get("spawn", 0), gp=r.get("spawn_graph_points", 0),
                              n=r.get("ai_nodes", 0), d=r.get("detail_models", 0))
            if unk:
                msg += "\n" + tr("dc.spawn_unknown", n=sum(unk.values()),
                                  list=", ".join(f"{k} ×{v}" for k, v in sorted(unk.items(), key=lambda x: -x[1])[:8]))
            QMessageBox.information(self, tr("dc.title"), msg)
            cur = (self._level_ctx or {}).get("node")
            if cur is not None:
                self._source_switch(cur, "compiled")
        self._run_bg(lambda: decompile.decompile(read, level_dir, out, prog), done)

    # ---- levels of other engines (Metro, Survarium): an SDK scene of a S.T.A.L.K.E.R. game to edit, then the game
    def _foreign_key(self, node):
        return f"foreign:{os.path.normcase(os.path.abspath(self.vfs.source))}|{node.path.lower()}"

    def _foreign_scene(self, node):
        """the SDK scene made earlier from this level of another engine: {"folder", "name"} when it is still on disk"""
        try:
            d = json.loads(self.settings.value(self._foreign_key(node), "") or "null")
        except (ValueError, TypeError):
            d = None
        if not d or not os.path.isfile(os.path.join(d["folder"], "rawdata", "levels", d["name"] + ".level")):
            return None
        return d

    def _open_in(self, folder, path):
        """mount another game folder and show a file of it (the tree, the view)"""
        self._after_mount = path
        self.open_path(folder)

    def _foreign_editor(self, node):
        """Editor on another game's level (a plugin's: Metro, Survarium...): its SDK scene in a S.T.A.L.K.E.R. game
        (made now, or the one made before), opened in the editor. Nothing is built: "To the game" does that
        (core.transfer.sdk_to_game)."""
        from .metro_dialog import MetroToXRayDialog
        from ..core import plugin_api
        pl, handle = plugin_api.level_of(node, self.vfs)
        if pl is None:
            return
        old = self._foreign_scene(node)
        if old is not None:
            box = QMessageBox(QMessageBox.Icon.Question, tr("fx.title"), tr("fx.exists", name=old["name"],
                              folder=old["folder"]), parent=self)
            b_open = box.addButton(tr("fx.open"), QMessageBox.ButtonRole.AcceptRole)
            b_new = box.addButton(tr("fx.again"), QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(b_open)
            box.exec()
            if box.clickedButton() is b_open:
                self._save_view_of(node)
                self._open_in(old["folder"], f"rawdata/levels/{old['name']}.level")
                return
            if box.clickedButton() is not b_new:
                return
        dlg = MetroToXRayDialog(self, pl.level_name(handle), self.settings, prefix="", keys=pl.editor_keys,
                                quality=False, extra=pl.editor_options)
        if not dlg.exec():
            return
        o = dlg.values()
        source = {"folder": self.vfs.source, "path": node.path}
        vfs = self.vfs
        if pl.editor_options:
            opts = dict(o.get("options") or {})
            cam = self.v_gl.cams[0] if self.v_gl.mode == "fly" else None     # where the view stands (a world)
            opts["center"] = (cam.eye.x(), cam.eye.y(), -cam.eye.z()) if cam is not None else None
            job = lambda prog: pl.to_sdk(handle, node, vfs, o["name"], o["folder"], o["target"], prog, source,  # noqa: E731
                                         options=opts)
        else:
            job = lambda prog: pl.to_sdk(handle, node, vfs, o["name"], o["folder"], o["target"], prog, source)  # noqa: E731
        key = self._foreign_key(node)

        def done(r):
            self.settings.setValue(key, json.dumps({"folder": o["folder"], "name": o["name"]}))
            sc = r["scene"]
            self.statusBar().showMessage(tr("fx.made", name=o["name"], obj=sc.get("static_objects", 0),
                                            mu=sc.get("mu_placed", 0), tex=sc.get("textures", 0)), 20000)
            if sc.get("warning"):          # a plugin's word on the scene (too heavy, …)
                self._log_status(sc["warning"])
                QMessageBox.warning(self, tr("fx.making"), sc["warning"])
            self._save_view_of(node)
            self._open_in(o["folder"], r["level"])
        self._run_progress(tr("fx.making"), job, done)

    def _save_view_of(self, node):
        try:
            self._remember_view()
        except Exception:  # noqa: BLE001 - only the camera
            pass

    def _foreign_points(self, node):
        """metro_points.json of an imported scene (its .level node), or None"""
        if node is None or not node.name.lower().endswith(".level"):
            return None
        n = self.vfs.find(node.path[:-len(".level")] + "/scene_object.part") if self.vfs else None
        if n is None or not n.disk:
            return None
        from ..core.transfer import POINTS_FILE
        p = os.path.join(os.path.dirname(n.disk), POINTS_FILE)
        if not os.path.isfile(p):
            return None
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _foreign_source(self, node):
        pts = self._foreign_points(node)
        src = (pts or {}).get("source")
        return src if src and src.get("folder") and os.path.exists(src["folder"]) else None

    def _foreign_back(self, src):
        """Editor -> Game of an imported scene: saved first, then its own game (Metro, Survarium) opens there"""
        if self.v_gl.edited:
            self._save_sdk_scene()
            if self.v_gl.edited:
                return
        self._open_in(src["folder"], src["path"])

    def _foreign_to_game(self, node):
        """To the game of an imported scene: built by our xrLC, the AI grid, the graph, the ticket
        (core.transfer.sdk_to_game) - the scene's edits included"""
        from ..core import transfer
        if self.v_gl.edited:
            self._save_sdk_scene()
            if self.v_gl.edited:
                return
        box = QMessageBox(QMessageBox.Icon.Question, tr("ge.button"), tr("fx.quality"), parent=self)
        b_d = box.addButton(tr("mx.draft"), QMessageBox.ButtonRole.AcceptRole)
        b_r = box.addButton(tr("mx.release"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(b_d)
        box.exec()
        if box.clickedButton() not in (b_d, b_r):
            return
        release = box.clickedButton() is b_r
        lvl = self.vfs.find(node.path[:-len(".level")] + "/scene_object.part").disk
        game_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(lvl))))
        name = node.name[:-len(".level")]
        o = {"name": name, "folder": game_folder}

        def after(r):
            self._refresh_written([os.path.join(r["gamedata"], *f.split("/")) for f in r.get("files", [])])
            self._exported(node, True)
        self._run_xray_transfer(o, lambda prog: transfer.sdk_to_game(name, game_folder, None, release, prog), after)

    def _run_progress(self, label, fn, done_ok, title=None):
        """fn(progress) in the background with a progress dialog; done_ok(result), or the error shown"""
        title = title or tr("fx.title")
        pd = QProgressDialog(label, None, 0, 500, self)
        pd.setWindowTitle(title)
        pd.setWindowModality(Qt.WindowModality.WindowModal)
        pd.setMinimumDuration(0)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.show()
        state = {"t0": time.monotonic()}

        def prog(i, n, what):
            state["p"] = (i, n, what)

        def tick():
            if "p" in state:
                i, n, what = state["p"]
                pd.setMaximum(max(1, int(n * 100)))
                pd.setValue(int(min(i, n) * 100))
                secs = int(time.monotonic() - state["t0"])
                pd.setLabelText(label + "\n" + str(what) + f"  ·  {secs // 60}:{secs % 60:02d}")
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(200)

        def done(r):
            timer.stop()
            pd.close()
            if isinstance(r, Exception):
                QMessageBox.warning(self, title, tr("mx.failed", e=r))
                return
            done_ok(r)
        self._run_bg(lambda: fn(prog), done)

    def _run_xray_transfer(self, o, fn, after=None):
        """fn(progress) -> to_game's report, in the background with a progress dialog; the report at the end"""
        pd = QProgressDialog(tr("mx.running"), None, 0, 500, self)
        pd.setWindowTitle(tr("mx.title"))
        pd.setWindowModality(Qt.WindowModality.WindowModal)
        pd.setMinimumDuration(0)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.show()
        state = {"t0": time.monotonic()}

        def prog(i, n, what):
            state["p"] = (i, n, what)

        def tick():
            if "p" in state:
                i, n, what = state["p"]
                pd.setMaximum(n * 100)
                pd.setValue(int(min(i, n) * 100))
                secs = int(time.monotonic() - state["t0"])
                pd.setLabelText(tr("mx.running") + "\n" + tr("mx.step_" + what) + f"  ·  {secs // 60}:{secs % 60:02d}")
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(200)

        def done(r):
            timer.stop()
            pd.close()
            if isinstance(r, Exception):
                QMessageBox.warning(self, tr("mx.title"), tr("mx.failed", e=r))
                return
            g, a, sc = r["graph"], r["ai"], r["scene"]
            lc = tr("mx.ticket", name=o["name"]) if g.get("ticket") else tr("mx.no_ticket", why=g.get("ticket_error", "-"))
            QMessageBox.information(self, tr("mx.title"), tr(
                "mx.done", name=o["name"], game=r["target"].upper(), gd=r["gamedata"], obj=sc.get("static_objects", 0),
                mu=sc.get("mu_placed", 0), lamps=sc.get("lamps", 0), tex=sc.get("textures", 0), nodes=a["nodes"],
                gp=g["graph_points"], lid=g["level_id"], secs=int(time.monotonic() - state["t0"]), lc=lc,
                items=(g.get("items") or {}).get("items", 0), npc=(g.get("npc") or {}).get("npc", 0),
                mon=(g.get("items") or {}).get("monsters", 0)))
            if after is not None:
                after(r)
        self._run_bg(lambda: fn(prog), done)

    def _refresh_written(self, paths, vpaths=()):
        """Files written or deleted on disk by an export or a build: the file tree takes them in (VFS.refresh: a
        loose file now wins over the archive's copy, a deleted one goes back to it) and what was read before is
        dropped (the preview cache: parsed levels, models, textures), so going back to the level shows what is on
        disk now. The views' textures and lightmaps go with every scene they load."""
        if self.vfs is not None:
            self.vfs.refresh(paths)
            self.vfs.relist(vpaths)              # by the tree's own paths: does not depend on how the disk path is spelt
        self._info_cache.clear()

    def _rescan_disk(self, path, sync_tree=True):
        """New files on disk (a decompiled scene): the folders up to them listed again."""
        if not self.vfs:
            return
        self._info_cache.clear()
        path = os.path.normcase(os.path.abspath(path))

        def walk(n):
            if n.is_dir and n.disk and path.startswith(os.path.normcase(os.path.abspath(n.disk))):
                n.listed = False
                n.ensure_listed()
                for c in list((n.children or {}).values()):
                    walk(c)
        walk(self.vfs.root)
        if self._search_mode or not sync_tree:
            return
        # the tree: items of the rescanned folders are made again (collapsed), new top folders added

        def sync(item, node):
            have = {item.child(i).data(0, NODE).name for i in range(item.childCount())}
            for c in node.sorted_children():
                if c.name not in have and item.childCount():
                    item.addChild(self._item(c))
            for i in range(item.childCount()):
                ch = item.child(i)
                cn = ch.data(0, NODE)
                if cn.is_dir and cn.disk and path.startswith(os.path.normcase(os.path.abspath(cn.disk))) and ch.childCount():
                    ch.takeChildren()
                    ch.setExpanded(False)
                    ch.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        root_item = self.tree.invisibleRootItem()
        have = {root_item.child(i).data(0, NODE).name for i in range(root_item.childCount())}
        for c in self.vfs.root.sorted_children():
            if c.name not in have:
                root_item.addChild(self._item(c))
        sync(root_item, self.vfs.root)

    def _load_xr2_level(self, node, stage):
        from ..core import xr2
        stage(0, 4, tr("load.reading", name=node.name))
        data = node.read()
        stage(1, 4, tr("load.objects"))
        i = node.path.lower().rfind("sources/projects/")
        index = self._xr2_index(node.path[:i] if i >= 0 else "")
        r = xr2.build_level(data, node.path, self._xr2_reader(), index=index,
                            progress=lambda i, n: stage(1, 4, tr("load.models", i=i, n=n)))
        i = node.path.lower().rfind("sources/projects/")
        res = self._resolver(node, [node.path[:i] + "sources/" if i >= 0 else ""])
        stage(3, 4, tr("load.vertices"))
        r["prep"] = GLView.prepare_scene(r["meshes"])
        return {"kind": "xr2level", "r": r, "res": res}

    # ---- back in the GUI thread
    def _load_done(self, token, node, res, err):
        if token != self._load_token:
            return   # the user has chosen another file meanwhile
        self._load_task = None
        self._load_show.stop()
        self.statusBar().clearMessage()
        rows = list(self._base_rows)
        if err is not None:
            if not isinstance(err, _Cancelled):
                self._load_failed(tr("view.error", e=err))
            return
        try:
            rows += self._show_result(node, res)
            self._cache_put(node, res)
        except Exception as e:  # noqa: BLE001
            self._load_failed(tr("view.error", e=e))
        self._set_props(rows)

    def _load_failed(self, text):
        """A file that would not open: when the 3D view was showing, it stays (with its buttons; the old scene was
        freed for the new one) and the message goes over it with a way back to the scene shown before - a click
        on it; otherwise the message page. Into the log either way."""
        self._log_status(text)
        gl = self.v_gl
        if gl is not None and gl.ok and getattr(self, "_gl_was", False):
            self.views.setCurrentWidget(gl)
            back = getattr(self, "_gl_last", None)
            cur = self._cur.path if self._cur is not None else None
            if back and back != cur:
                gl.show_note(text + "\n" + tr("view.back", name=back.rsplit("/", 1)[-1]), 60000)
                gl.hint.mousePressEvent = lambda _e, p=back: (gl.hint.hide(), self._reveal(p))
            else:
                gl.show_note(text, 60000)
            return
        self._msg(text)

    # ---- the preview cache: a file read once is shown again without reading it, until it changes
    CACHE_KINDS = ("text", "image", "hex", "audio", "model", "particles", "dds", "unknown")
    CACHE_BUDGET = 512 << 20

    def _cache_key(self, node):
        stamp = None
        disk = getattr(node, "disk", None)
        if disk:
            try:
                st = os.stat(disk)
                stamp = (st.st_mtime_ns, st.st_size)
            except OSError:
                return None
        return (id(self.vfs), node.path or node.name, node.size, stamp)

    def _cache_get(self, node):
        key = self._cache_key(node)
        c = self._info_cache.get("preview")
        if key is None or not c or key not in c:
            return None
        c.move_to_end(key)
        return c[key][0]

    def _cache_put(self, node, res):
        if res.get("kind") not in self.CACHE_KINDS and res.get("kind") not in ("archive",):
            return
        key = self._cache_key(node)
        if key is None:
            return
        from collections import OrderedDict
        c = self._info_cache.setdefault("preview", OrderedDict())
        size = max(1, node.size if node.size > 0 else 0) * (3 if res["kind"] in ("model", "image", "text") else 1)
        c[key] = (res, size)
        c.move_to_end(key)
        while len(c) > 1 and sum(v[1] for v in c.values()) > self.CACHE_BUDGET:
            c.popitem(last=False)

    def _reread(self):
        """Cache -> Re-read: what was kept is dropped, the open file is read again."""
        self._info_cache.clear()
        self.statusBar().showMessage(tr("menu.reread_done"), 4000)
        cur, self._cur = self._cur, None
        if cur is not None and self.vfs:
            self._preview(cur)

    def _show_result(self, node, res):
        rows, kind = [], res["kind"]
        if kind == "archive":
            arc = res["arc"]
            rows.append((tr("prop.type"), tr("prop.archive")))
            if arc:
                rows += [(tr("prop.files"), arc.info.get("files", "")), (tr("prop.layout"), arc.info.get("layout", ""))]
                if arc.info.get("encrypted"):
                    rows.append((tr("prop.encrypted"), arc.info["encrypted"]))
                self._msg(tr("view.archive_hint") + ("\n\n" + arc.info["header"] if arc.info.get("header") else ""))
            return rows
        if kind == "level":
            self._sdk_ctx = None
            rows = self._show_level(res)
            pl = res["r"].get("plugin")
            if pl is not None:              # Editor: the level as an X-Ray SDK scene - the way into S.T.A.L.K.E.R.
                n_ = res["node"]
                self.v_gl.set_source_choice("compiled", self._foreign_scene(n_) is not None,
                                            lambda: self._foreign_editor(n_))
                self.v_gl._src_btns["sdk"].setToolTip(tr("mx.editor_tip"))
            else:
                self._source_switch(res["node"], "compiled")
            self._restore_view(res["node"])
            self._set_place_ctx(None if pl else "compiled", res["node"])     # nothing of X-Ray to place there
            if pl is not None:
                try:
                    extra = pl.level_rows(res["r"])
                except Exception as e:  # noqa: BLE001
                    extra = [("plugin", str(e))]
                rows = [(tr("prop.format") if k == "format" else k, v) for k, v in extra] + rows[1:]
            return rows
        if kind == "sdklevel":
            r = res["r"]
            self._level_ctx = None
            self._sdk_ctx = {"node": res["node"]}
            self._level_edit = None
            self.v_gl.set_prepared(r["prep"], res["res"], "fly")
            self._show_3d()
            self._show_outliner(r["instances"])
            self._source_switch(res["node"], "sdk")
            if any(I.get("ps_ref") for I in r["instances"]):
                self.v_gl.set_particles(self._sdk_particle_lib(res["node"]))
            self.v_gl.set_sky_catalog(self._sky_catalog(res["node"]))
            self._restore_view(res["node"])
            self._set_place_ctx("sdk", res["node"])
            rows += [(tr("prop.format"), tr("prop.sdk_level")), (tr("prop.objects"), r["objects"]),
                     (tr("prop.placed"), tr("prop.placed_val", n=len(r["instances"]), m=r["models"]))]
            mk = r.get("markers") or {}
            if mk.get("spawn"):
                rows.append((tr("prop.spawn"), tr("prop.spawn_val", n=mk["spawn"], m=mk.get("spawn_models", 0))))
            if r["missing"]:
                rows.append((tr("prop.missing"), f"{len(r['missing'])}: " + ", ".join(r["missing"][:5])))
            rows += [(tr("prop.verts"), r["verts"]), (tr("prop.tris"), r["tris"])]
            return rows
        if kind == "xr2level":
            r = res["r"]
            self.v_gl.set_prepared(r["prep"], res["res"], "fly")
            self._show_3d()
            rows += [(tr("prop.format"), "X-Ray 2.0 project.xprj"), (tr("prop.objects"), r["objects"]),
                     ("", ", ".join(f"{k} {v}" for k, v in sorted(r["counts"].items(), key=lambda x: -x[1])[:8])),
                     (tr("prop.placed"), tr("prop.placed_val", n=r["placed"], m=r["models"]))]
            if r["cells"]:
                rows.append((tr("prop.terrain"), tr("prop.cells", n=r["cells"])))
            if r["renamed"]:
                rows.append((tr("prop.renamed"), len(r["renamed"])))
            if r["missing"]:
                rows.append((tr("prop.missing"), f"{len(r['missing'])}: " + ", ".join(r["missing"][:5])))
            rows += [(tr("prop.batches"), len(r["meshes"])), (tr("prop.verts"), r["verts"]), (tr("prop.tris"), r["tris"])]
            return rows
        if kind == "particles":
            lib = res["lib"]
            self.v_particles.show_library(lib, res["res"])
            self.views.setCurrentWidget(self.v_particles)
            rows += [(tr("prop.format"), tr("ps.format", v=lib["version"])), (tr("ps.effects_l"), len(lib["effects"])),
                     (tr("ps.groups_l"), len(lib["groups"]))]
            if lib["first_gen"]:
                rows.append((tr("ps.first_gen"), lib["first_gen"]))
            soc = sum(1 for e in lib["effects"].values() if e.get("layout") == "soc")
            if soc:
                rows.append((tr("ps.soc_layout"), soc))
            if lib["errors"]:
                rows.append((tr("ps.errors"), f"{len(lib['errors'])}: " + "; ".join(lib["errors"][:3])))
            return rows
        if kind == "image":
            i = self.v_image.show_image(res["img"], res["info"])
            rows += [(tr("prop.format"), i.get("format", "")), (tr("prop.dims"), i.get("dims", ""))]
            if i.get("mips"):
                rows.append((tr("prop.mips"), i["mips"]))
            if i.get("cut"):
                rows.append((tr("prop.cut"), tr("prop.cut_val", n=i["cut"])))
            if i.get("cube"):
                rows.append(("", tr("prop.cube")))
            self.views.setCurrentWidget(self.v_image)
            return rows
        if kind == "audio":
            i = self.v_audio.show_data(res["data"], node.name)
            rows.append((tr("prop.format"), i.get("format", "")))
            self.views.setCurrentWidget(self.v_audio)
            return rows
        if kind == "model":
            m = res["m"]
            if res["prep"] is not None and self.v_gl and self.v_gl.ok:
                self.v_gl.set_prepared(res["prep"], res["res"], "orbit")
                self._restore_view(node)
            else:
                self.v_model.show_model(m)
            tex = sorted({x["texture"] for x in m["meshes"] if x["texture"]})
            rows += [(tr("prop.format"), m["format"]), (tr("prop.type"), m["type"]), (tr("prop.meshes"), len(m["meshes"])),
                     (tr("prop.verts"), m["verts"]), (tr("prop.tris"), m["tris"])]
            if m["bones"]:
                rows.append((tr("prop.bones"), len(m["bones"])))
            if m["motion_refs"]:
                rows.append((tr("prop.motions"), ", ".join(m["motion_refs"])))
            elif m.get("motions"):
                rows.append((tr("prop.motions"), len(m["motions"])))
            if m.get("bind"):
                rows.append((tr("prop.bind"), tr("prop.bind_" + m["bind"])))
            if m.get("missing"):
                rows.append((tr("prop.missing"), ", ".join(m["missing"])))
            if m.get("skeleton"):
                rows.append((tr("prop.skeleton"), m["skeleton"]))
            rows += [(tr("prop.textures") if i == 0 else "", t) for i, t in enumerate(tex)]
            self._show_3d(m)
            return rows
        if kind == "text":
            lines = self.v_text.show_text(res["text"], node.name)
            rows += [(tr("prop.encoding"), res["enc"]), (tr("prop.lines"), lines)]
            self.views.setCurrentWidget(self.v_text)
            return rows
        if res.get("note"):
            rows.append(("", res["note"]))
        self.v_hex.show_data(res["data"])
        self.views.setCurrentWidget(self.v_hex)
        return rows

    def _show_3d(self, model=None):
        """Switch to the OpenGL view; when the context fails to start, fall back (models: software view)."""
        if not (self.v_gl and self.v_gl.ok):
            self.views.setCurrentWidget(self.v_model)
            return
        self.views.setCurrentWidget(self.v_gl)

        def check():
            if self.v_gl.ok:
                return
            if model is not None:
                self.v_model.show_model(model)
                self.views.setCurrentWidget(self.v_model)
            else:
                self._msg(tr("view.no_gl", e=self.v_gl.error))
        QTimer.singleShot(100, check)

    def _resolver(self, node, extra=()):
        """Texture lookup for a model or level: `textures` folders up the tree from the file (`maps` in the 2001
        demos), then the game's. DDS first, then TGA and BMP of the early builds."""
        bases = list(extra)
        n = node.parent
        while n is not None:
            n.ensure_listed()
            for sub in ("textures", "maps"):
                if n.children and sub in n.children:
                    bases.append((n.path + "/" + sub + "/").lstrip("/"))
            n = n.parent
        for b in ("gamedata/textures/", "textures/"):
            if b not in bases:
                bases.append(b)
        vfs = self.vfs

        def node_of(name, ext=None):
            name = name.replace("\\", "/")
            for b in bases:
                for e in ((ext,) if ext else (".dds", ".tga", ".bmp")):
                    f = vfs.find(b + name + e)
                    if f is not None and not f.is_dir:
                        return f
            return None

        def get(name):
            f = node_of(name)
            return f.read() if f is not None else None
        get.node = node_of
        # all the textures of a scene asked for at once: a solid 7z cuts them out in one pass
        get.prefetch = lambda names: vfs.prefetch([node_of(n) for n in names])
        return get

    def _find_up(self, node, rel):
        """A game file by its path inside gamedata: looked for up the tree from `node`, then in gamedata/."""
        n = node.parent
        while n is not None:
            f = self.vfs.find((n.path + "/" + rel).lstrip("/"))
            if f is not None and not f.is_dir:
                return f
            n = n.parent
        f = self.vfs.find("gamedata/" + rel)
        return f if f is not None and not f.is_dir else None

    def _level_materials(self, node, meshes, res):
        """Lightmaps, detail textures and terrain layers for the level meshes. Returns a note about the terrain."""
        from ..core import materials
        cache = self.vfs.__dict__.setdefault("_mat", {})
        if "shx" not in cache:
            f = self._find_up(node, "shaders.xr")
            cache["shx"] = materials.parse_shaders_xr(f.read()) if f else {}
            f = self._find_up(node, "textures/textures.ltx")
            cache["assoc"] = materials.parse_associations(f.read().decode("cp1251", "replace")) if f else {}
            cache["thm"] = {}
        shx, assoc, thm = cache["shx"], cache["assoc"], cache["thm"]
        # the .thm of every surface asked for in one go (a solid 7z cuts them all out in one pass, not one each)
        self.vfs.prefetch([res.node(t.replace("\\", "/"), ".thm") for t in {m["texture"].split(",")[0].strip()
                                                                             for m in meshes if m.get("texture")} if t not in thm])
        note, tnote, tsize = "", "", -1   # tnote: from the biggest terrain mesh (texture terrain\*), preferred
        for m in meshes:
            tex, shader = m["texture"].lower(), m["shader"].lower()
            terr = tex.startswith(("terrain\\", "terrain/"))
            lm = m.get("lmap", "")
            if lm.lower().startswith("lmap#") and not res.node(lm) and res.node(lm + "_1"):
                m["lmap"] = lm + "_1"
            det = assoc.get(tex)
            if det is None and tex:
                if tex not in thm:
                    f = res.node(tex.replace("\\", "/"), ".thm")
                    thm[tex] = materials.thm_detail(f.read()) if f else None
                det = thm[tex]
            info = shx.get(shader)
            scale = det[1] if det else 100.0
            if info and info["layers"] and res.node((tex + "_mask").replace("\\", "/")):
                m["layers"], m["mask"], m["dscale"] = info["layers"], tex + "_mask", scale
                note = tr("prop.terrain_mask", s=f"{scale:g}")
                if terr and len(m["idx"]) > tsize:
                    tnote, tsize = note, len(m["idx"])
            elif info and info["detail"]:
                m["detail"], m["dscale"] = info["detail"], scale
                note = note or tr("prop.terrain_det", d=info["detail"], s=f"{scale:g}")
                if terr and len(m["idx"]) > tsize:
                    tnote, tsize = tr("prop.terrain_det", d=info["detail"], s=f"{scale:g}"), len(m["idx"])
            elif det:
                m["detail"], m["dscale"] = det
        return tnote or note

    def _show_level(self, res):
        r, terrain, grass = res["r"], res["terrain"], res["grass"]
        self._level_ctx = {"node": res["node"], "spawn": (r.get("spawn") or {}).get("path"), "sun": r.get("sun")}
        self._level_edit = None
        self.v_gl.set_prepared(r["prep"], res["res"], "fly")
        if r.get("stream") is not None:          # a world loaded around the camera (S.T.A.L.K.E.R. 2)
            self.v_gl.set_stream(r["stream"])
        self._show_3d()
        self._show_outliner(r.get("instances") or [])
        rows = [(tr("prop.format"), tr("prop.level", v=r["version"])), (tr("prop.visuals"), r["visuals"]), (tr("prop.shown"), r["shown"])]
        if r["skipped"]:
            rows.append((tr("prop.skipped"), r["skipped"]))
        lm = len({m["lmap"] for m in r["meshes"] if m.get("lmap")})
        if lm:
            rows.append((tr("prop.lmaps"), lm))
        if terrain:
            rows.append((tr("prop.terrain"), terrain))
        if isinstance(grass, dict) and grass["items"]:
            rows.append((tr("prop.grass"), tr("prop.grass_val", n=grass["items"], t=grass["tris"], k=round(grass["keep"] * 100))))
        elif isinstance(grass, str):
            rows.append((tr("prop.grass"), grass))
        props = sum(1 for I in r.get("instances", []) if I["kind"] == "prop")
        if props:
            rows.append((tr("prop.props"), tr("prop.props_val", n=props)))
        sp = r.get("spawn")
        if sp and "error" in sp:
            rows.append((tr("prop.spawn"), sp["error"]))
        elif sp:
            rows.append((tr("prop.spawn"), tr("prop.spawn_val", n=sp["objects"], m=sp["models"])))
        self.v_gl.set_sky_catalog(r.get("sky") or [])
        ps = r.get("particles")
        if ps and ps.get("error"):
            rows.append((tr("prop.particles"), ps["error"]))
        elif ps:
            self.v_gl.set_particles(ps["lib"])
            rows.append((tr("prop.particles"), tr("prop.particles_val", n=ps["objects"], k=ps["known"]) if ps["lib"]
                         else tr("prop.particles_nolib", n=ps["objects"])))
        rows += [(tr("prop.batches"), len(r["meshes"])), (tr("prop.verts"), r["verts"]), (tr("prop.tris"), r["tris"])]
        return rows

    # ------------------------------------------------------------------ menu, unpack
    def _menu(self, pos):
        nodes = self.tree.nodes()
        if not nodes:
            return
        m = QMenu(self)
        m.addAction(tr("menu.unpack"), self.unpack_selected)
        m.addAction(tr("pack.menu"), lambda: self._pack_nodes(nodes))
        n = nodes[0]
        if len(nodes) == 1 and n.name.lower() == "level" and n.parent is not None and "level.geom" in (n.parent.children or {}):
            m.addAction(tr("dc.menu"), lambda: self._decompile_level(n))
        if len(nodes) == 1:
            from ..core import plugin_api
            if plugin_api.level_of(n, self.vfs)[0] is not None:
                m.addAction(tr("mx.menu"), lambda: self._foreign_editor(n))
        if len(nodes) == 1:
            if n.is_archive or (n.is_dir and n.disk):
                m.addAction(tr("menu.open_as_root"), lambda: self.open_path(n.materialize() if n.is_archive else n.disk))
            m.addAction(tr("menu.copy_path"), lambda: QGuiApplication.clipboard().setText(n.path.replace("/", "\\")))
            if n.disk and n.archive is None:
                m.addAction(tr("menu.reveal"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(n.disk if n.is_dir else os.path.dirname(n.disk))))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def mounted_archives(self):
        return [a.path for a in self.vfs.archives] if self.vfs and os.path.isdir(self.vfs.source) else []

    def unpack_selected(self):
        nodes = self.tree.nodes()
        if not nodes:
            QMessageBox.information(self, tr("unpack.title"), tr("unpack.nothing"))
            return
        self._unpack(nodes)

    def unpack_all(self):
        if self.vfs:
            self._unpack(self.vfs.root.sorted_children())

    def _unpack(self, nodes):
        if self.task:
            return
        dest = QFileDialog.getExistingDirectory(self, tr("unpack.choose"), self.settings.value("unpack_dir", ""))
        if not dest:
            return
        self.settings.setValue("unpack_dir", dest)
        dlg = QProgressDialog(tr("unpack.collect"), tr("unpack.cancel"), 0, 0, self)
        dlg.setWindowTitle(tr("unpack.title"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(520)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)

        skip = self.mounted_archives()

        def work(task):
            files = unpack.collect(nodes, skip)
            return unpack.extract(files, dest, lambda d, t, name: task.progress.emit(d, t, name), lambda: task.cancel)

        def prog(d, t, name):
            dlg.setMaximum(max(t, 1))
            dlg.setValue(d)
            if name:
                dlg.setLabelText(tr("unpack.progress", d=d, t=t, name=name[-70:]))

        def done(res, err):
            self.task = None
            dlg.close()
            if err is not None:
                QMessageBox.warning(self, tr("err.title"), str(err))
                return
            n, errors = res
            box = QMessageBox(self)
            box.setWindowTitle(tr("unpack.title"))
            box.setText(tr("unpack.done_err", n=n, e=len(errors)) if errors else tr("unpack.done", n=n))
            if errors:
                box.setDetailedText("\n".join(errors[:500]))
            b = box.addButton(tr("unpack.open_folder"), QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            if box.clickedButton() is b:
                QDesktopServices.openUrl(QUrl.fromLocalFile(dest))

        self.task = Task(work, self)
        self.task.progress.connect(prog)
        self.task.done.connect(done)
        dlg.canceled.connect(lambda: setattr(self.task, "cancel", True) if self.task else None)
        self.task.start()
        dlg.show()

    # ------------------------------------------------------------------ the whole game into rawdata
    def decompile_all(self):
        """every level as an SDK scene and every model of meshes/ as an .object, into the game's rawdata"""
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout
        from ..core import decompile_all as da
        if self.vfs is None:
            QMessageBox.information(self, tr("da.title"), tr("da.no_game"))
            return
        groot = "gamedata/" if self.vfs.find("gamedata") is not None else ""
        if self.vfs.find(groot + "levels") is None and self.vfs.find(groot + "meshes") is None:
            QMessageBox.information(self, tr("da.title"), tr("da.no_game"))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("da.title"))
        lay = QVBoxLayout(dlg)
        info = QLabel(tr("da.info"))
        info.setWordWrap(True)
        lay.addWidget(info)
        c_l, c_m, c_o = QCheckBox(tr("da.levels")), QCheckBox(tr("da.models")), QCheckBox(tr("da.overwrite"))
        c_l.setChecked(True)
        c_m.setChecked(True)
        for c in (c_l, c_m, c_o):
            lay.addWidget(c)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if not dlg.exec() or not (c_l.isChecked() or c_m.isChecked()):
            return
        src = self.vfs.source if os.path.isdir(self.vfs.source) else os.path.dirname(self.vfs.source)
        out = os.path.join(src, "rawdata")
        if not os.access(src, os.W_OK):
            out = QFileDialog.getExistingDirectory(self, tr("dc.pick"), self.settings.value("export_dir", ""))
            if not out:
                return
        vfs = self.vfs

        def read(rel):
            n = vfs.find(groot + rel)
            return n.read() if n is not None and not n.is_dir else None

        def lst(d):
            n = vfs.find(groot + d)
            return [(c.name, c.is_dir) for c in n.sorted_children()] if n is not None and n.is_dir else []
        state = {"cancel": False}
        pd = QProgressDialog(tr("da.running"), tr("unpack.cancel"), 0, 1000, self)
        pd.setWindowTitle(tr("da.title"))
        pd.setWindowModality(Qt.WindowModality.WindowModal)
        pd.setMinimumDuration(0)
        pd.setMinimumWidth(520)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.canceled.connect(lambda: state.update(cancel=True))
        pd.show()
        t0 = time.monotonic()

        def prog(i, n, what):
            state["p"] = (i, n, what)

        def tick():
            if "p" in state:
                i, n, what = state["p"]
                pd.setMaximum(max(1, int(n)))
                pd.setValue(int(min(i, n)))
                secs = int(time.monotonic() - t0)
                pd.setLabelText(tr("da.running") + "\n" + str(what)[-80:] + f"  ·  {secs // 60}:{secs % 60:02d}")
        timer = QTimer(self)
        timer.timeout.connect(tick)
        timer.start(200)

        def done(r):
            timer.stop()
            state["cancel"] = True
            pd.close()
            if isinstance(r, da.Cancelled):
                self.statusBar().showMessage(tr("dc.cancelled"), 8000)
                self._rescan_disk(out)
                return
            if isinstance(r, Exception):
                QMessageBox.warning(self, tr("da.title"), tr("mx.failed", e=r))
                return
            self._rescan_disk(out)
            box = QMessageBox(QMessageBox.Icon.Information, tr("da.title"), tr(
                "da.done", path=out, l=len(r["levels"]), le=len(r["level_errors"]), m=r["models"],
                mk=r["models_kept"], ms=sum(r["models_skipped"].values())), parent=self)
            det = [f"{k}: {v}" for k, v in r["level_errors"].items()] + [f"{k}: {v}" for k, v in r["models_skipped"].items()]
            if det:
                box.setDetailedText("\n".join(det))
            box.exec()
        self._run_bg(lambda: da.run(read, lst, out, c_l.isChecked(), c_m.isChecked(), prog,
                                    lambda: state["cancel"], c_o.isChecked()), done)

    # ------------------------------------------------------------------ packing
    def pack_disk_folder(self):
        """a folder on disk (a gamedata, or a mod's) -> an archive"""
        from ..core import pack
        d = QFileDialog.getExistingDirectory(self, tr("pack.disk"), self.settings.value("pack_dir", ""))
        if not d:
            return
        self.settings.setValue("pack_dir", d)
        self._pack_run(pack.folder_items(d), os.path.basename(d.rstrip("/\\")))

    def _pack_nodes(self, nodes):
        """the selected folders, files or archives of the tree -> one archive. Paths start where gamedata does: a
        selected gamedata packs its content, gamedata/textures packs as textures/..., an archive its files."""
        from ..core import unpack
        items, seen = [], set()
        for f, rel in unpack.collect(nodes, self.mounted_archives()):
            parts = rel.replace("\\", "/").split("/")
            if parts and parts[0].lower() == "gamedata":
                parts = parts[1:]
            elif len(parts) > 1 and any(n.is_archive and n.name == parts[0] for n in nodes):
                parts = parts[1:]
                if parts and parts[0].lower() == "gamedata":
                    parts = parts[1:]
            r = "/".join(parts)
            if r and r.lower() not in seen:
                seen.add(r.lower())
                items.append((r, f.read))
        if not items:
            return
        self._pack_run(items, nodes[0].name)

    def _pack_run(self, items, stem):
        from ..core import pack
        out, _f = QFileDialog.getSaveFileName(self, tr("pack.title"), os.path.join(
            self.settings.value("pack_out", "") or "", "gamedata.db_" + re.sub(r"[^0-9A-Za-z_]+", "_", stem).lower()),
            "X-Ray (*.db* *.xdb*);;* (*)")
        if not out:
            return
        self.settings.setValue("pack_out", os.path.dirname(out))

        def done(r):
            QMessageBox.information(self, tr("pack.title"), tr("pack.done", n=r["files"], mb=f"{r['bytes'] / 1048576:.1f}",
                                                                path=r["path"]))
        self._run_progress(tr("pack.running"), lambda prog: pack.pack(out, items, "gamedata",
                                                                       lambda i, n, w: prog(i, n, w)), done,
                           tr("pack.title"))

    # ------------------------------------------------------------------ drop in
    def dragEnterEvent(self, e):
        if e.source() is None and e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.statusBar().showMessage(tr("drop.hint"))

    def dragLeaveEvent(self, _):
        self.statusBar().clearMessage()

    def dropEvent(self, e):
        urls = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            e.acceptProposedAction()
            QTimer.singleShot(0, lambda: self.open_path(urls[0]))

    def sizeHint(self):
        return QSize(1360, 820)
