"""Docs: the controls, the README and the notes of the program in a window of their own (the menu bar's Docs).

Only files that already sit next to the program: docs/CONTROLS*.md (keys and mouse of every view), README and
docs/*.md. The interface language picks CONTROLS.<lang>.md and README.<lang>.md when they exist.
"""
import os
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLineEdit, QListWidget, QSplitter, QTextBrowser, QVBoxLayout, QWidget

from . import i18n
from .i18n import tr


def app_root():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _localised(folder, stem):
    """stem.<lang>.md, else stem.md."""
    for name in (f"{stem}.{i18n.current}.md", f"{stem}.md"):
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            return p
    return None


def documents():
    """[(title, path)]: controls first, then the README, then the other notes in docs/."""
    root = app_root()
    docs = os.path.join(root, "docs")
    out = []
    p = _localised(docs, "CONTROLS")
    if p:
        out.append((tr("docs.controls"), p))
    p = _localised(root, "README")
    if p:
        out.append(("README", p))
    if os.path.isdir(docs):
        for name in sorted(os.listdir(docs)):
            if name.lower().endswith(".md") and not name.upper().startswith("CONTROLS"):
                out.append((name[:-3], os.path.join(docs, name)))
    return out


class DocsWindow(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("docs.title"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(980, 680)
        self.docs = documents()
        self.list = QListWidget()
        self.list.setStyleSheet("QListWidget::item { padding: 5px 8px; }")
        for title, _p in self.docs:
            self.list.addItem(title)
        self.list.currentRowChanged.connect(self._show)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.find = QLineEdit()
        self.find.setPlaceholderText(tr("docs.find"))
        self.find.setClearButtonEnabled(True)
        self.find.returnPressed.connect(self._find_next)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.find)
        rl.addWidget(self.view, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.list)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([200, 760])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(split)
        if self.docs:
            self.list.setCurrentRow(0)

    def _show(self, row):
        if not 0 <= row < len(self.docs):
            return
        path = self.docs[row][1]
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            text = str(e)
        self.view.document().setBaseUrl(self.view.source().fromLocalFile(os.path.dirname(path) + os.sep))
        self.view.document().setDefaultStyleSheet("p { margin: 6px 0; } h1, h2, h3 { margin-top: 14px; } "
                                                  "td, th { padding: 4px 8px; }")
        self.view.setMarkdown(text)

    def _find_next(self):
        t = self.find.text()
        if t and not self.view.find(t):
            cur = self.view.textCursor()
            cur.movePosition(cur.MoveOperation.Start)
            self.view.setTextCursor(cur)
            self.view.find(t)
