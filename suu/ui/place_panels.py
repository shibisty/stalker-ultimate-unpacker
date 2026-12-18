"""The spawner and the library of static objects: lists of what can be put on the open level (after sdk-python's
spawner panel).

A row goes on the level two ways: dragged onto the 3D view (it stands where it is dropped), or Enter / double click /
the button (it stands in front of the camera, on whatever is under the middle of the view). Placed objects are kept
with the level's save until they are exported (compiled level) or saved (SDK scene)."""
from PyQt6.QtCore import QMimeData, Qt, pyqtSignal
from PyQt6.QtGui import QDrag
from PyQt6.QtWidgets import (QAbstractItemView, QLabel, QLineEdit, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                             QWidget)

from .glview_mime import PLACE_MIME
from .i18n import tr

ROLE = Qt.ItemDataRole.UserRole


class PlaceList(QWidget):
    placeRequested = pyqtSignal(list)          # payloads of the selected rows
    previewRequested = pyqtSignal(str)         # the current row: its model is wanted for the preview

    def __init__(self, filter_hint, button_text, note, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self._groups = {}
        self.filter = QLineEdit()
        self.filter.setPlaceholderText(filter_hint)
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(lambda _t: self._rebuild())
        self.status = QLabel("")
        self.status.setProperty("muted", True)
        self.status.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setDragEnabled(True)
        self.tree.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.tree.startDrag = self._start_drag          # type: ignore[method-assign]
        self.tree.itemActivated.connect(lambda *_a: self._place())
        self.tree.currentItemChanged.connect(self._current)
        from .thumb import Thumb
        self.thumb = Thumb()
        self.thumb.set_meshes(None, tr("pl.preview_hint"))
        self.button = QPushButton(button_text)
        self.button.clicked.connect(self._place)
        hint = QLabel(tr("pl.short"))
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        hint.setToolTip(note)
        self.button.setToolTip(note)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.filter)
        lay.addWidget(self.status)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.thumb)
        lay.addWidget(self.button)
        lay.addWidget(hint)
        self.set_enabled(False, "")

    def add_button(self, text, slot, tip=""):
        """One more action under the list (enabled together with placing)."""
        b = QPushButton(text)
        b.setToolTip(tip)
        b.clicked.connect(lambda _c=False: slot())
        lay = self.layout()
        lay.insertWidget(lay.indexOf(self.button) + 1, b)
        self._extra = getattr(self, "_extra", []) + [b]
        b.setEnabled(self.button.isEnabled())
        return b

    def set_enabled(self, on, why=""):
        """Placing works only over a level of the right kind; the list stays readable."""
        self.button.setEnabled(on)
        for b in getattr(self, "_extra", []):
            b.setEnabled(on)
        self._on = on
        if why:
            self.status.setText(why)

    def set_groups(self, groups, status=""):
        """groups: {title: [(label, payload, tooltip)]} or [(title, rows)] (kept in that order)."""
        self._order = [t for t, _r in groups] if isinstance(groups, list) else None
        self._groups = dict(groups)
        self.status.setText(status)
        self._rebuild()

    def _rebuild(self):
        self.tree.clear()
        needle = self.filter.text().strip().lower()
        n = 0
        titles = self._order if getattr(self, "_order", None) else sorted(self._groups, key=lambda t: t.lower())
        for title in titles:
            rows = [r for r in self._groups[title] if not needle or needle in r[0].lower() or needle in r[1].lower()
                    or needle in (r[2] or "").lower()]
            if not rows:
                continue
            head = QTreeWidgetItem(self.tree, [f"{title}  ({len(rows)})"])
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for label, payload, tip in sorted(rows, key=lambda r: r[0].lower()):
                it = QTreeWidgetItem(head, [label])
                it.setData(0, ROLE, payload)
                it.setToolTip(0, tip or payload)
            head.setExpanded(bool(needle))
            n += len(rows)
        if needle:
            self.status.setText(tr("pl.found", n=n))

    def _current(self, it, _prev=None):
        payload = it.data(0, ROLE) if it is not None else None
        if payload:
            self.thumb.set_meshes(None, tr("pl.preview_loading"))
            self.previewRequested.emit(payload)

    def show_preview(self, payload, meshes, caption=""):
        it = self.tree.currentItem()
        if it is None or it.data(0, ROLE) != payload:
            return                              # another row is current by now
        self.thumb.set_meshes(meshes, caption if meshes else tr("pl.preview_none"))

    def selected(self):
        return [it.data(0, ROLE) for it in self.tree.selectedItems() if it.data(0, ROLE)]

    def _place(self):
        rows = self.selected()
        if rows and self._on:
            self.placeRequested.emit(rows)

    def _start_drag(self, _actions):
        rows = self.selected()
        if not rows or not self._on:
            return
        mime = QMimeData()
        mime.setData(PLACE_MIME, rows[0].encode("utf-8"))
        drag = QDrag(self.tree)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)
