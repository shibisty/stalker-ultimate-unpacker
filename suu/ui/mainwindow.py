"""Main window: start page (games, recent), browser (tree + preview + properties), unpacking, drag and drop."""
import html
import json
import os
import shutil
import tempfile

from PyQt6.QtCore import QMimeData, QSettings, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QDrag, QGuiApplication
from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFileIconProvider, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSizePolicy, QSplitter,
                             QStackedWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_NAME, APP_VERSION
from ..core import unpack
from ..core.archive import cache_dir
from ..core.vfs import VFS
from . import i18n, theme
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
    ("@game.mods_title", "game.mods", "badge.untested", "mods"),
    ("S.T.A.L.K.E.R. Enhanced Edition", "game.ee", "badge.untested", "ee"),
    ("S.T.A.L.K.E.R. 2: Heart of Chornobyl", "game.s2", "badge.planned", "s2"),
    ("@game.any_title", "game.any", "", "any"),
]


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
        if self.vfs:
            self._populate()
            self.stack.setCurrentIndex(1)

    def _tools(self):
        """Theme button + language list (shared by both pages)."""
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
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

    def _card(self, title, desc, badge="", last=False):
        b = QPushButton()
        b.setObjectName("card")
        b.setProperty("last", last)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setMinimumHeight(74)
        lay = QVBoxLayout(b)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(3)
        top = QHBoxLayout()
        t = QLabel(f"<b>{html.escape(title)}</b>")
        t.setWordWrap(True)
        top.addWidget(t, 1)
        if badge:
            bd = QLabel(badge)
            bd.setObjectName("badge")
            top.addWidget(bd, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(top)
        d = QLabel(desc)
        d.setProperty("muted", True)
        d.setWordWrap(True)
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
                c = self._card(game or os.path.basename(path), path + (f"\n{tr('start.last')}" if i == 0 else ""), last=i == 0)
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
        self.v_gl = GLView() if GLView else None
        for v in (self.v_msg, self.v_text, self.v_hex, self.v_image, self.v_audio, self.v_model) + ((self.v_gl,) if self.v_gl else ()):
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
        self.task.progress.connect(lambda i, n, name: self.statusBar().showMessage(tr("status.mounting", name=name, i=i + 1, n=n)))
        self.task.done.connect(lambda v, err: self._mounted(v, err, path, select))
        self.task.start()

    def _mounted(self, vfs, err, path, select):
        QApplication.restoreOverrideCursor()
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
        self._cur = node
        self.v_audio.stop()
        if self.v_gl and self.views.currentWidget() is self.v_gl:
            self.v_gl.clear()   # free the buffers of the previous model or level
        self.file_title.setText(node.path or node.name)
        rows = [(tr("prop.path"), node.path)]
        if node.is_dir:
            rows.append((tr("prop.type"), tr("prop.folder")))
            self._msg(node.name)
        else:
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
            try:
                rows += self._preview_file(node)
            except Exception as e:  # noqa: BLE001
                self._msg(tr("view.error", e=e))
        self.props.setHtml('<table cellspacing="0">' + "".join(self._row(k, v) for k, v in rows) + "</table>")

    def _msg(self, text):
        self.v_msg.setText(text)
        self.views.setCurrentWidget(self.v_msg)

    def _preview_file(self, node):
        rows = []
        if node.is_archive:
            rows.append((tr("prop.type"), tr("prop.archive")))
            try:
                node.ensure_listed()
                arc = node.opened
                if arc:
                    rows.append((tr("prop.files"), arc.info.get("files", "")))
                    rows.append((tr("prop.layout"), arc.info.get("layout", "")))
                    if arc.info.get("encrypted"):
                        rows.append((tr("prop.encrypted"), arc.info["encrypted"]))
                    self._msg(tr("view.archive_hint") + ("\n\n" + arc.info["header"] if arc.info.get("header") else ""))
                    return rows
            except Exception as e:  # noqa: BLE001
                self._msg(tr("view.error", e=e))
                return rows
        if node.size > PREVIEW_LIMIT:
            self._msg(tr("view.too_big", s=human(node.size)))
            return rows
        if node.name.lower() == "level" and node.parent is not None and self.v_gl and self.v_gl.ok:
            node.parent.ensure_listed()
            head = node.read_head(16)
            if len(head) >= 8 and int.from_bytes(head[:4], "little") & 0x7FFFFFFF < 64:
                return rows + self._preview_level(node)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = node.read()
        finally:
            QApplication.restoreOverrideCursor()
        kind = kind_of(node.name, data[:4096])
        if kind == "image":
            try:
                i = self.v_image.show_data(data, node.name)
                rows += [(tr("prop.format"), i.get("format", "")), (tr("prop.dims"), i.get("dims", ""))]
                if i.get("mips"):
                    rows.append((tr("prop.mips"), i["mips"]))
                if i.get("cube"):
                    rows.append(("", tr("prop.cube")))
                self.views.setCurrentWidget(self.v_image)
                return rows
            except Exception as e:  # noqa: BLE001
                rows.append(("", str(e)))
                kind = "hex"
        if kind == "audio":
            i = self.v_audio.show_data(data, node.name)
            rows.append((tr("prop.format"), i.get("format", "")))
            self.views.setCurrentWidget(self.v_audio)
            return rows
        if kind == "model":
            try:
                from ..core import ogf
                m = ogf.parse(data)
                if self.v_gl and self.v_gl.ok:
                    self.v_gl.set_scene(m["meshes"], self._resolver(node), "orbit")
                else:
                    self.v_model.show_model(m)
                tex = sorted({x["texture"] for x in m["meshes"] if x["texture"]})
                rows += [(tr("prop.format"), f"OGF v{m['version']}"), (tr("prop.type"), m["type"]), (tr("prop.meshes"), len(m["meshes"])),
                         (tr("prop.verts"), m["verts"]), (tr("prop.tris"), m["tris"])]
                if m["bones"]:
                    rows.append((tr("prop.bones"), len(m["bones"])))
                if m["motion_refs"]:
                    rows.append((tr("prop.motions"), ", ".join(m["motion_refs"])))
                rows += [(tr("prop.textures") if i == 0 else "", t) for i, t in enumerate(tex)]
                self._show_3d(m)
                return rows
            except Exception as e:  # noqa: BLE001
                rows.append(("", str(e)))
                kind = "hex"
        if kind == "text":
            text, enc = decode_text(data)
            lines = self.v_text.show_text(text, node.name)
            rows += [(tr("prop.encoding"), enc), (tr("prop.lines"), lines)]
            self.views.setCurrentWidget(self.v_text)
            return rows
        self.v_hex.show_data(data)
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
        """Texture lookup for a model or level: `textures` folders up the tree from the file, then the game's."""
        bases = list(extra)
        n = node.parent
        while n is not None:
            if n.children and "textures" in n.children:
                bases.append((n.path + "/textures/").lstrip("/"))
            n = n.parent
        for b in ("gamedata/textures/", "textures/"):
            if b not in bases:
                bases.append(b)
        vfs = self.vfs

        def get(name):
            for b in bases:
                f = vfs.find(b + name + ".dds")
                if f is not None and not f.is_dir:
                    return f.read()
            return None
        return get

    def _preview_level(self, node):
        from ..core import level
        geom = (node.parent.children or {}).get("level.geom")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = node.read()
            # XRLC 12 and older keep the geometry in the `level` file itself
            r = level.parse(data, geom.read() if geom is not None else None)
        except level.LevelError as e:
            self._msg(tr("view.no_geom") if geom is None else tr("view.error", e=e))
            return []
        finally:
            QApplication.restoreOverrideCursor()
        self.v_gl.set_scene(r["meshes"], self._resolver(node, [node.parent.path + "/"]), "fly")
        self._show_3d()
        rows = [(tr("prop.format"), tr("prop.level", v=r["version"])), (tr("prop.visuals"), r["visuals"]), (tr("prop.shown"), r["shown"])]
        if r["skipped"]:
            rows.append((tr("prop.skipped"), r["skipped"]))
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
