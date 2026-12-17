"""Export of an edited level: where the files are read from, the folder taken as gamedata, what will be written."""
import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton)

from ..core import level_export, spawn
from .i18n import tr


def gamedata_root(path):
    i = path.lower().rfind("levels/")
    return path[:i] if i >= 0 else ""


class ExportDialog(QDialog):
    def __init__(self, parent, vfs, ctx, instances, edited, edit=None, placer=None, note=""):
        super().__init__(parent)
        self.edit = edit                     # LevelEdit: recomputed files (collision, AI grid, graph)
        self.setWindowTitle(tr("exp.title"))
        self.vfs, self.instances, self.edited = vfs, instances, edited
        self.settings = getattr(parent, "settings", None)
        node = ctx["node"]
        self.root = gamedata_root(node.path)                      # inside the VFS
        self.rel_level = node.path[len(self.root):]                # levels/<name>/level
        self.rel_spawn = self.rel_level + ".spawn"
        self.rel_all = "spawns/all.spawn"
        props = sorted(k for k in edited if instances[k]["kind"] == "prop")
        objs = sorted(k for k in edited if instances[k]["kind"] == "spawn" and not instances[k].get("placed"))
        self.placer = placer
        self.placed = [I for I in (placer._placed_list() if placer is not None else [])
                       if I["placed"]["payload"].startswith("spawn")]
        self.props, self.objs = props, objs
        self.files = ([self.rel_level] if props else []) + ([self.rel_spawn, self.rel_all] if objs or self.placed else [])
        for rel in sorted(edit.out) if edit is not None else ():
            if rel not in self.files:
                self.files.append(rel)
        from_archive = any(self._vnode(f) is not None and self._vnode(f).archive is not None for f in self.files)
        disk_root = ""
        if node.disk and node.archive is None:
            d = node.disk.replace("\\", "/")
            if d.lower().endswith(self.rel_level.lower()):
                disk_root = d[:-len(self.rel_level)].rstrip("/")

        g = QGridLayout(self)
        g.addWidget(QLabel((note + "\n" if note else "") + tr("exp.what", p=len(props), o=len(objs)) +
                           (("\n" + tr("exp.placed", n=len(self.placed))) if self.placed else "")), 0, 0, 1, 3)
        g.addWidget(QLabel(tr("exp.source")), 1, 0)
        self.src = QComboBox()
        self.src.addItem(tr("exp.src_loaded"), "")
        self.src.addItem(tr("exp.src_folder"), None)
        self.src.activated.connect(self._pick_source)
        g.addWidget(self.src, 1, 1, 1, 2)
        if edit is not None and edit.out:      # recomputed from the loaded files: no other source
            self.src.setEnabled(False)
        g.addWidget(QLabel(tr("exp.target")), 2, 0)
        last = self.settings.value("export_dir", "") if self.settings else ""
        self.dst = QLineEdit(disk_root or last)
        self.dst.setPlaceholderText(tr("exp.target_hint"))
        self.dst.textChanged.connect(self._refresh)
        g.addWidget(self.dst, 2, 1)
        b = QPushButton(tr("exp.browse"))
        b.clicked.connect(self._browse)
        g.addWidget(b, 2, 2)
        hint = QLabel(tr("exp.archive_hint") if from_archive else tr("exp.root_hint"))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #c98a2b;" if from_archive else "")
        g.addWidget(hint, 3, 0, 1, 3)
        self.list = QLabel()
        self.list.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        g.addWidget(self.list, 4, 0, 1, 3)
        self.bak = QCheckBox(tr("exp.backup"))
        self.bak.setChecked(True)
        g.addWidget(self.bak, 5, 0, 1, 3)
        note = QLabel(self._status_text())
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a96a3;")
        g.addWidget(note, 6, 0, 1, 3)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._do)
        bb.rejected.connect(self.reject)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText(tr("exp.do"))
        g.addWidget(bb, 7, 0, 1, 3)
        self.setMinimumWidth(620)
        self._refresh()

    def _status_text(self):
        """What was recomputed and what is stale."""
        ed = self.edit
        rows = []
        for key, stale in (("collision", lambda: bool(ed.moved_props("cf_matrix"))),
                           ("ai", lambda: bool(ed.moved_props("cf_matrix") or ed.ai_rects)),
                           ("graph", lambda: bool(ed.moved_objects("graph_matrix"))),
                           ("light", lambda: bool(ed.moved_props("light_matrix")))):
            if ed is not None and ed.done.get(key) and not stale():
                rows.append("✓ " + tr("rc." + key))
            else:
                rows.append("— " + tr("rc." + key) + ": " + tr("exp.not_recomputed"))
        return tr("exp.notes2") + "\n" + "\n".join(rows)

    # ---- sources
    def _vnode(self, rel):
        n = self.vfs.find(self.root + rel)
        return n if n is not None and not n.is_dir else None

    def _read(self, rel):
        if self.edit is not None and rel in self.edit.out:
            return self.edit.out[rel]
        src = self.src.currentData()
        if src:
            p = os.path.join(src, *rel.split("/"))
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    return f.read()
        n = self._vnode(rel)
        return n.read() if n is not None else None

    def _pick_source(self, i):
        if self.src.itemData(i) is not None:
            return
        d = QFileDialog.getExistingDirectory(self, tr("exp.src_folder"))
        if d:
            self.src.insertItem(i, d, d)
            self.src.setCurrentIndex(i)
        else:
            self.src.setCurrentIndex(0)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, tr("exp.target"), self.dst.text())
        if d:
            self.dst.setText(d)

    def _refresh(self):
        d = self.dst.text().strip()
        rows = []
        for f in self.files:
            full = os.path.join(d, *f.split("/")) if d else f
            rows.append(("⟳ " if d and os.path.exists(full) else "+ ") + full)
        self.list.setText("\n".join(rows))
        self.ok.setEnabled(bool(d))

    # ---- export
    def build(self):
        """-> {relative path: bytes}"""
        out = {}
        if self.edit is not None:
            out.update(self.edit.out)
        if self.props:
            data = self._read(self.rel_level)
            if data is None:
                raise level_export.ExportError(self.rel_level + ": " + tr("exp.missing"))
            out[self.rel_level] = level_export.export(data, self.instances, set(self.props))
        if self.objs:
            from .glview import decompose
            moves = []
            for k in self.objs:
                I = self.instances[k]
                pos, hpb, _s = decompose(I["matrix"])
                moves.append((I["obj"], tuple(map(float, pos)), (float(hpb[1]), float(hpb[0]), float(hpb[2]))))
            data = self._read(self.rel_spawn)
            if data is None:
                raise level_export.ExportError(self.rel_spawn + ": " + tr("exp.missing"))
            out[self.rel_spawn] = spawn.export(data, self._match(spawn.level_spawn(data), moves))
            data = self._read(self.rel_all)
            if data is not None:
                out[self.rel_all] = spawn.export(data, self._match(spawn.all_spawn(data), moves))
        if self.placed and self.placer is not None:
            self._add_placed(out)
        return out

    def _add_placed(self, out):
        """Objects from the spawner: new ones appended to all.spawn and level.spawn; ones an earlier export already
        wrote (same name in the file) are moved there instead."""
        from ..core import spawner
        from .glview import decompose
        all_data = out.get(self.rel_all) or self._read(self.rel_all)
        if all_data is None:
            raise level_export.ExportError(self.rel_all + ": " + tr("exp.missing"))
        lvl = out.get(self.rel_spawn) or self._read(self.rel_spawn) or b""
        moves_all, moves_lvl = [], []
        in_all = {o["name"]: o for o in spawn.all_spawn(all_data)}
        in_lvl = {o["name"]: o for o in spawn.level_spawn(lvl)} if lvl else {}
        for I in self.placed:
            pos, hpb, _s = decompose(I["matrix"])
            p, a = tuple(map(float, pos)), (float(hpb[1]), float(hpb[0]), float(hpb[2]))
            name = I["placed"]["name"]
            if name in in_all:
                moves_all.append((in_all[name], p, a))
            if name in in_lvl:
                moves_lvl.append((in_lvl[name], p, a))
        if moves_all:
            all_data = spawn.export(all_data, moves_all)
        if moves_lvl:
            lvl = spawn.export(lvl, moves_lvl)
        level_dir = self.rel_level.rsplit("/", 1)[0] + "/"
        r = self.placer.placed_spawn_packets(self._read, all_data, level_dir)
        if r is not None:
            all_data, packets = r
            have = set(in_lvl)
            lvl = spawner.append_level_spawn(lvl, [pk for pk in packets
                                                   if spawn.packet(pk, 0, len(pk))["name"] not in have])
        out[self.rel_all] = all_data
        out[self.rel_spawn] = lvl

    @staticmethod
    def _match(objs, moves):
        """The same objects in another file: by name and the original position (names repeat across levels in
        all.spawn - breakable objects are all "meshes\\brkbl#N.ogf")."""
        by = {}
        for o in objs:
            by.setdefault(o["name"], []).append(o)
        out = []
        for obj, p, a in moves:
            known = [obj["pos"], *obj.get("saved", [])]     # as loaded, or as an earlier export wrote it
            same = [o for o in by.get(obj["name"], ()) if any(max(abs(x - y) for x, y in zip(o["pos"], k)) < 1e-3 for k in known)]
            if len(same) == 1:
                out.append((same[0], p, a))
        return out

    def _do(self):
        d = self.dst.text().strip()
        try:
            files = self.build()
            written = []
            for rel, data in files.items():
                p = os.path.join(d, *rel.split("/"))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if self.bak.isChecked() and os.path.isfile(p) and not os.path.exists(p + ".bak"):
                    os.replace(p, p + ".bak")
                with open(p, "wb") as f:
                    f.write(data)
                written.append(p)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, tr("exp.title"), tr("exp.failed", e=e))
            return
        for k in self.props + self.objs:       # the next export may read these files back
            I = self.instances[k]
            I.setdefault("saved", []).append(I["matrix"].copy())
            if I["kind"] == "spawn":
                from .glview import decompose
                I["obj"].setdefault("saved", []).append(tuple(map(float, decompose(I["matrix"])[0])))
        if self.settings:
            self.settings.setValue("export_dir", d)
        QMessageBox.information(self, tr("exp.title"), tr("exp.done", files="\n".join(written)))
        self.accept()
