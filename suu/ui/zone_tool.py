"""The anomaly field tool: anomalies scattered over the ground (AI nodes) around the middle of the view, and in CS /
CoP the anomal zone that spawns artefacts there - with its artefact ways and, in CoP, layers (one of them, picked by
the game at random, is switched on)."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QListWidgetItem, QSpinBox, QVBoxLayout)

from .i18n import tr


def _checklist(rows, checked=()):
    w = QListWidget()
    w.setMinimumHeight(140)
    for label, key in rows:
        it = QListWidgetItem(label if label == key else f"{label}  ({key})")
        it.setData(Qt.ItemDataRole.UserRole, key)
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        it.setCheckState(Qt.CheckState.Checked if key in checked else Qt.CheckState.Unchecked)
        w.addItem(it)
    return w


def _checked(w):
    return [w.item(i).data(Qt.ItemDataRole.UserRole) for i in range(w.count())
            if w.item(i).checkState() == Qt.CheckState.Checked]


class AnomalyFieldDialog(QDialog):
    def __init__(self, anomalies, artefacts, game, prefix, parent=None):
        """anomalies / artefacts: [(label, section)]; game: "soc" / "cs" / "cop"."""
        super().__init__(parent)
        self.setWindowTitle(tr("af.title"))
        self.game = game
        lay = QVBoxLayout(self)
        note = QLabel(tr("af.note"))
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel(tr("af.anomalies")))
        self.anoms = _checklist(anomalies)
        left.addWidget(self.anoms, 1)
        row.addLayout(left, 1)
        form = QFormLayout()
        self.name = QLineEdit(prefix)
        form.addRow(tr("af.name"), self.name)
        self.count = QSpinBox()
        self.count.setRange(1, 300)
        self.count.setValue(12)
        form.addRow(tr("af.count"), self.count)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(2, 500)
        self.radius.setValue(20)
        self.radius.setSuffix(" m")
        form.addRow(tr("af.radius"), self.radius)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.5, 100)
        self.spacing.setValue(4)
        self.spacing.setSuffix(" m")
        form.addRow(tr("af.spacing"), self.spacing)
        self.seed = QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(1)
        form.addRow(tr("af.seed"), self.seed)
        row.addLayout(form, 1)
        lay.addLayout(row)
        self.zone = QGroupBox(tr("af.zone"))
        self.zone.setCheckable(True)
        self.zone.setChecked(game in ("cs", "cop"))
        self.zone.setEnabled(game in ("cs", "cop"))
        if game == "soc":
            self.zone.setToolTip(tr("af.zone_soc"))
        zl = QHBoxLayout(self.zone)
        al = QVBoxLayout()
        al.addWidget(QLabel(tr("af.artefacts")))
        self.arts = _checklist(artefacts)
        al.addWidget(self.arts, 1)
        zl.addLayout(al, 1)
        zf = QFormLayout()
        self.ways = QSpinBox()
        self.ways.setRange(1, 12)
        self.ways.setValue(3)
        zf.addRow(tr("af.ways"), self.ways)
        self.max_arts = QSpinBox()
        self.max_arts.setRange(1, 12)
        self.max_arts.setValue(3)
        zf.addRow(tr("af.max_arts"), self.max_arts)
        self.layers = QSpinBox()
        self.layers.setRange(1, 6)
        self.layers.setValue(1)
        self.layers.setEnabled(game == "cop")
        self.layers.setToolTip(tr("af.layers_tip"))
        zf.addRow(tr("af.layers"), self.layers)
        zl.addLayout(zf, 1)
        lay.addWidget(self.zone)
        self.soc_note = QLabel(tr("af.zone_soc") if game == "soc" else "")
        self.soc_note.setWordWrap(True)
        self.soc_note.setVisible(game == "soc")
        lay.addWidget(self.soc_note)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.warn = QLabel("")
        self.warn.setStyleSheet("color: #e0a040;")
        lay.addWidget(self.warn)

    def _ok(self):
        if not _checked(self.anoms):
            self.warn.setText(tr("af.need_anomaly"))
            return
        if self.zone.isChecked() and self.zone.isEnabled() and not _checked(self.arts):
            self.warn.setText(tr("af.need_artefact"))
            return
        if not self.name.text().strip():
            self.warn.setText(tr("af.need_name"))
            return
        self.accept()

    def values(self):
        z = self.zone.isChecked() and self.zone.isEnabled()
        return {"anomalies": _checked(self.anoms), "name": self.name.text().strip().replace(" ", "_"),
                "count": self.count.value(), "radius": self.radius.value(), "spacing": self.spacing.value(),
                "seed": self.seed.value(), "zone": z, "artefacts": _checked(self.arts) if z else [],
                "ways": self.ways.value(), "max_artefacts": self.max_arts.value(),
                "layers": self.layers.value() if self.game == "cop" else 1}
