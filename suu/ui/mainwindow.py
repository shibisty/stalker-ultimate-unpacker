"""Main window: start page (games, recent), browser (tree + preview + properties), unpacking, drag and drop."""
import html
import json
import os
import struct
import shutil
import tempfile

from PyQt6.QtCore import QMimeData, QSettings, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QDrag, QGuiApplication
from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFileIconProvider, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QScrollArea, QSizePolicy, QSplitter,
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

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("shibisty", "StalkerUltimateUnpacker")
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
        QApplication.instance().setStyleSheet(theme.qss(self.theme))
        self.setWindowTitle(APP_NAME)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.stack.addWidget(self._start_page())
        self.stack.addWidget(self._browser_page())
        self.statusBar().showMessage("")
        self.status_bar = QProgressBar()
        self.status_bar.setMaximumWidth(220)
        self.status_bar.setMaximumHeight(12)
        self.status_bar.setTextVisible(False)
        self.status_bar.hide()
        self.statusBar().addPermanentWidget(self.status_bar)
        if self.vfs:
            self._populate()
            self.stack.setCurrentIndex(1)

    def _tools(self):
        """Theme button + language list (shared by both pages)."""
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        c = QPushButton(tr("btn.cache"))
        c.clicked.connect(self._cache_dialog)
        lay.addWidget(c)
        b = QPushButton(tr("btn.theme_light") if self.theme == "dark" else tr("btn.theme_dark"))
        b.clicked.connect(self._toggle_theme)
        combo = QComboBox()
        for code, name in i18n.languages():
            combo.addItem(name, code)
        combo.setCurrentIndex(max(0, combo.findData(i18n.current)))
        combo.activated.connect(lambda i: self._set_lang(combo.itemData(i)))
        lay.addWidget(b)
        lay.addWidget(combo)
        return w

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
        head.addWidget(self._tools())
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
        for title, dk, bk, gid in CARDS:
            title = tr(title[1:]) if title.startswith("@") else title
            if match(title, tr(dk)):
                c = self._card(title, tr(dk), tr(bk) if bk else "")
                c.clicked.connect(self.choose_file if gid == "any" else self.choose_folder)
                gc.append(c)
        section(tr("start.games"), gc)

    def _browser_page(self):
        page = QWidget()
        page.setObjectName("page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QFrame()
        top.setObjectName("topbar")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(8, 6, 8, 6)
        for key, slot, primary in (("btn.home", self.go_home, False), ("btn.open_folder", self.choose_folder, False),
                                   ("btn.open_file", self.choose_file, False), ("btn.unpack_sel", self.unpack_selected, True),
                                   ("btn.unpack_all", self.unpack_all, False)):
            b = QPushButton(tr(key))
            if primary:
                b.setObjectName("primary")
            b.clicked.connect(slot)
            tl.addWidget(b)
        self.game_label = QLabel("")
        self.game_label.setProperty("muted", True)
        self.game_label.setMinimumWidth(0)
        self.game_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tl.addSpacing(10)
        tl.addWidget(self.game_label, 1)
        tl.addWidget(self._tools())
        lay.addWidget(top)

        split = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(split, 1)
        # left: filter + tree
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
        split.addWidget(left)
        # centre: preview
        mid = QWidget()
        mid.setObjectName("page")
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(8, 6, 8, 6)
        self.file_title = QLabel("")
        self.file_title.setObjectName("fileTitle")
        self.file_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ml.addWidget(self.file_title)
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
        self.load_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.load_label.setWordWrap(True)
        self.load_bar = QProgressBar()
        self.load_bar.setMaximumWidth(420)
        self.load_bar.setTextVisible(False)
        cancel = QPushButton(tr("unpack.cancel"))
        cancel.clicked.connect(self._cancel_load)
        for w in (self.load_label, self.load_bar, cancel):
            ll2.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        ll2.addStretch(2)
        self.v_gl = GLView() if GLView else None
        for v in (self.v_msg, self.v_load, self.v_text, self.v_hex, self.v_image, self.v_audio, self.v_model) + ((self.v_gl,) if self.v_gl else ()):
            self.views.addWidget(v)
        ml.addWidget(self.views, 1)
        split.addWidget(mid)
        # right: properties
        right = QWidget()
        right.setObjectName("panel")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 8, 8, 8)
        h = QLabel(tr("prop.title").upper())
        h.setObjectName("h2")
        rl.addWidget(h)
        self.props = QTextBrowser()
        self.props.setFrameShape(QFrame.Shape.NoFrame)
        self.props.setOpenLinks(False)
        rl.addWidget(self.props, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([340, 700, 300])
        return page

    # ------------------------------------------------------------------ settings
    def _recent(self):
        try:
            return [r for r in json.loads(self.settings.value("recent_json", "[]")) if len(r) == 2 and os.path.exists(r[0])]
        except (ValueError, TypeError):
            return []

    def _toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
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
        self.settings.setValue("geometry", self.saveGeometry())
        self.v_audio.stop()
        shutil.rmtree(os.path.join(cache_dir(), "drag"), ignore_errors=True)
        super().closeEvent(e)

    # ------------------------------------------------------------------ opening
    def go_home(self):
        self.v_audio.stop()
        self._fill_cards()
        self.stack.setCurrentIndex(0)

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
        self.vfs = vfs
        self._cur = None
        game = vfs.game[1]
        if select is None:
            self.settings.setValue("recent_json", json.dumps([[path, game]] + [r for r in self._recent() if r[0] != path][:11]))
        self._populate()
        self.stack.setCurrentIndex(1)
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
        self.game_label.setText(f"{game}  ·  {v.source}")
        self.setWindowTitle(f"{v.title} — {APP_NAME}")
        msg = tr("status.mounted", game=game, a=len(v.archives), f=sum(len(a.entries) for a in v.archives))
        if v.errors:
            msg += "  ·  " + tr("status.errors", n=len(v.errors)) + ": " + "; ".join(v.errors[:3])
        self.statusBar().showMessage(msg)
        self.views.setCurrentWidget(self.v_msg)
        self.v_msg.setText(tr("view.empty"))
        self.file_title.setText("")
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
        if not self.vfs:
            return
        text = self.filter.text().strip()
        if len(text) < 2:
            if self._search_mode:
                self._populate_keep_filter()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            limit = 3000
            res = self.vfs.search(text, limit)
        finally:
            QApplication.restoreOverrideCursor()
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

    def _preview(self, node):
        """Show a file: the properties at once, the content after a background load (reading from an archive,
        unpacking, parsing a model or a level) - the window stays responsive, a progress bar shows the stages."""
        self._cur = node
        self._load_token += 1
        if self._load_task is not None:
            self._load_task.cancel = True   # the old load stops at its next stage; its result is dropped
        self.v_audio.stop()
        if self.v_gl and self.views.currentWidget() is self.v_gl:
            self.v_gl.clear()   # free the buffers of the previous model or level
        self.file_title.setText(node.path or node.name)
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
        if gl and node.name.lower() == "level" and node.parent is not None:
            node.parent.ensure_listed()
            head = node.read_head(16)
            if len(head) >= 8 and int.from_bytes(head[:4], "little") & 0x7FFFFFFF < 64:
                return self._load_level(node, stage)
        stage(0, 2, tr("load.reading", name=node.name))
        data = node.read()
        stage(1, 2, tr("load.parsing", name=node.name))
        if node.name.lower().endswith(".fog_vol"):   # OGSR: binary fog volumes, shown decoded as LTX
            try:
                from ..core import ogsr
                return {"kind": "text", "text": ogsr.fog_vol_text(data), "enc": tr("prop.decoded")}
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
        kind = kind_of(node.name, data[:4096])
        if kind == "image":
            try:
                img, info = ImageView.decode(data, node.name)
                return {"kind": "image", "img": img, "info": info}
            except Exception as e:  # noqa: BLE001
                return {"kind": "hex", "data": data, "note": str(e)}
        if kind == "model":
            try:
                m = self._parse_model(node, data)
                res = self._resolver(node, [m["tex_base"]] if m.get("tex_base") else ())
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
        stage(5, N, tr("load.vertices"))
        r["prep"] = GLView.prepare_scene(r["meshes"])
        # every texture of the level asked for now: a solid 7z cuts them out while the geometry goes to the card
        res.prefetch(sorted({t for c in r["prep"]["cpu"] for t in c["tex"] if t}))
        return {"kind": "level", "r": r, "res": res, "terrain": terrain, "grass": grass}

    def _xr2_index(self, root):
        """File names of all models under <root>exported/models (for project paths that moved), once per mount."""
        from ..core import xr2
        cache = self.vfs.__dict__.setdefault("_xr2_index", {})
        if root not in cache:
            base = self.vfs.find(root + "exported/models")
            rels = [rel for _n, rel in base.walk_files()] if base is not None and base.is_dir else []
            cache[root] = xr2.model_index(rels)
        return cache[root]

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
                self._msg(tr("view.error", e=err))
            return
        try:
            rows += self._show_result(node, res)
        except Exception as e:  # noqa: BLE001
            self._msg(tr("view.error", e=e))
        self._set_props(rows)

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
            return self._show_level(res)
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
        self.v_gl.set_prepared(r["prep"], res["res"], "fly")
        self._show_3d()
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
        rows += [(tr("prop.batches"), len(r["meshes"])), (tr("prop.verts"), r["verts"]), (tr("prop.tris"), r["tris"])]
        return rows

    # ------------------------------------------------------------------ menu, unpack
    def _menu(self, pos):
        nodes = self.tree.nodes()
        if not nodes:
            return
        m = QMenu(self)
        m.addAction(tr("menu.unpack"), self.unpack_selected)
        n = nodes[0]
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
