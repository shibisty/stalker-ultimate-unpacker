"""A Metro level into a S.T.A.L.K.E.R. game: where (the game folder), which game, the level's name, the quality."""
import os
import re

from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QVBoxLayout)

from .i18n import tr


class MetroToXRayDialog(QDialog):
    TARGETS = ("", "soc", "cs", "cop")

    def __init__(self, parent, level_name, settings):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle(tr("mx.title"))
        lay = QVBoxLayout(self)
        info = QLabel(tr("mx.info"))
        info.setWordWrap(True)
        lay.addWidget(info)
        form = QFormLayout()
        self.folder = QLineEdit(settings.value("metro_target_dir", "") or "")
        b = QPushButton(tr("mx.browse"))
        b.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        form.addRow(tr("mx.folder"), row)
        self.target = QComboBox()
        for t in self.TARGETS:
            self.target.addItem(tr("mx.target_" + (t or "auto")), t)
        form.addRow(tr("mx.target"), self.target)
        self.name = QLineEdit(re.sub(r"[^0-9a-z_]+", "_", ("metro_" + level_name).lower()))
        form.addRow(tr("mx.name"), self.name)
        self.quality = QComboBox()
        self.quality.addItem(tr("mx.draft"), False)
        self.quality.addItem(tr("mx.release"), True)
        form.addRow(tr("mx.quality"), self.quality)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(560, self.sizeHint().height())

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, tr("mx.folder"), self.folder.text())
        if d:
            self.folder.setText(d)

    def _ok(self):
        f = self.folder.text().strip()
        if not f or not os.path.isdir(f) or not re.fullmatch(r"[0-9a-z_]+", self.name.text().strip()):
            self.folder.setFocus()
            return
        self.settings.setValue("metro_target_dir", f)
        self.accept()

    def values(self):
        return {"folder": self.folder.text().strip(), "target": self.target.currentData() or None,
                "name": self.name.text().strip(), "release": bool(self.quality.currentData())}
