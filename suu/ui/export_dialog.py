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
    def __init__(self, parent, vfs, ctx, instances, edited, edit=None, placer=None, note="", base=None,
                 removed_spawn=(), ways=(), patrols=None):
        super().__init__(parent)
        self.removed_spawn = list(removed_spawn)   # names of spawn objects deleted in the scene
        self.ways = list(ways)                     # artefact ways to add: [{"name", "points": [position]}]
        self.patrols = patrols or {}               # patrol paths changed in the scene: {"set": [path], "drop": [name]}
        self.base = base                     # export_base.LevelBase: files are read from the game's own ones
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
        self.has_lvl = ((base.read(self.rel_spawn) if base is not None else None) is not None
                        or self._vnode(self.rel_spawn) is not None)  # CS / CoP levels have none: all.spawn only
        self.files = ([self.rel_level] if props else []) + ((([self.rel_spawn] if self.has_lvl else []) + [self.rel_all])
                                                            if objs or self.placed else [])
        if (self.ways or self.patrols.get("set") or self.patrols.get("drop")) and self.rel_all not in self.files:
            self.files.append(self.rel_all)
        for rel in sorted(edit.out) if edit is not None else ():
            if rel not in self.files:
                self.files.append(rel)
        for rel in (((self.rel_all, self.rel_spawn) if self.has_lvl else (self.rel_all,)) if self.removed_spawn else ()):
            if rel not in self.files:
                self.files.append(rel)
        self.restore = {}                    # base mode: earlier exports' files of this level no export writes now
        if base is not None:
            for rel in sorted(base.merged()):
                if rel not in self.files:
                    self.files.append(rel)
            self.restore = base.stale([base.level_dir], self.files)
            for rel in sorted(self.restore):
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
        if self.base is not None:
            return self.base.read(rel)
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
        if self.base is not None:
            out.update(self.base.merged())
            out.update({rel: data for rel, data in self.restore.items() if data is not None})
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
            if data is not None:
                out[self.rel_spawn] = spawn.export(data, self._match(spawn.level_spawn(data), moves))
            data = self._read(self.rel_all)
            if data is not None:
                out[self.rel_all] = spawn.export(data, self._match(spawn.all_spawn(data), moves))
        if self.placed and self.placer is not None:
            self._add_placed(out)
        # zones edited in the scene or placed and edited: size, power, artefact count, type - into their packets
        zedits = {self.instances[k]["name"]: self.instances[k] for k in self.objs
                  if self.instances[k].get("zone_edit") or self.instances[k].get("spawn_edit")}
        zedits.update({I["placed"]["name"]: I for I in self.placed if I.get("zone_edit") or I.get("spawn_edit")})
        if zedits:
            from ..core import spawner, zones

            placed_names = {I["placed"]["name"] for I in self.placed}

            def here(obj, I):
                """the packet is this scene object, not one of the same name on another level (all.spawn holds every
                level's objects, and names such as light_alarm_glass_0002 repeat between levels)"""
                if obj["name"] in placed_names:
                    return True
                o = I.get("obj") or {}
                known = [p for p in [o.get("pos"), *o.get("saved", [])] if p is not None]
                if I.get("matrix") is not None:
                    from .glview import decompose
                    known.append(tuple(map(float, decompose(I["matrix"])[0])))
                pos = obj.get("pos")
                if pos is None or not known:
                    return False
                return any(max(abs(x - y) for x, y in zip(pos, k)) < 0.01 for k in known)

            def fn(obj, pk):
                I = zedits.get(obj["name"])
                if I is None or not here(obj, I):
                    return None
                ze = I.get("zone_edit")
                if ze:
                    pk = spawner.zone_packet(pk, ze, zones.scaled(I["shapes"], ze.get("scale", 1.0)) if I.get("shapes") else [])
                return spawner.edit_packet(pk, I.get("spawn_edit"))
            data = out.get(self.rel_all) or self._read(self.rel_all)
            if data:
                data, n = spawner.map_all_spawn(data, fn)
                if n:
                    out[self.rel_all] = data
            data = out.get(self.rel_spawn) or self._read(self.rel_spawn)
            if data:
                data, n = spawner.map_level_spawn(data, fn)
                if n:
                    out[self.rel_spawn] = data
        # anomalies moved here or placed as a copy of another: their own artefact points (as xrAI makes them)
        zone_names = [self.instances[k]["obj"]["name"] for k in self.objs if self.instances[k].get("obj")]
        zone_names += [I["placed"]["name"] for I in self.placed]
        if zone_names:
            from ..core import spawner
            data = out.get(self.rel_all) or self._read(self.rel_all)
            if data is not None:
                level_dir = self.rel_level.rsplit("/", 1)[0] + "/"
                data, made = spawner.regen_artefacts(data, zone_names, lambda rel: out.get(rel) or self._read(rel),
                                                     level_dir)
                if made:
                    out[self.rel_all] = data
        ways = self.ways + (self.placer.tool_paths() if self.placer is not None and hasattr(self.placer, "tool_paths")
                            else [])
        if ways:                                  # anomal zones' artefact ways: patrol paths of all.spawn
            from ..core import spawner
            data = out.get(self.rel_all) or self._read(self.rel_all)
            if data is not None:
                level_dir = self.rel_level.rsplit("/", 1)[0] + "/"
                out[self.rel_all] = spawner.set_patrol_paths(
                    data, spawner.ways_to_paths(lambda rel: out.get(rel) or self._read(rel), level_dir, ways))
        if self.patrols.get("set") or self.patrols.get("drop"):     # way points moved or deleted in the scene
            from ..core import spawner
            data = out.get(self.rel_all) or self._read(self.rel_all)
            if data is not None:
                out[self.rel_all] = spawner.set_patrol_paths(data, self.patrols.get("set", []), self.patrols.get("drop", []))
        if self.removed_spawn:                    # spawn objects deleted in the scene
            from ..core import spawner
            data = out.get(self.rel_all) or self._read(self.rel_all)
            if data is not None:
                out[self.rel_all], _n = spawner.remove_all_spawn(data, self.removed_spawn)
            data = out.get(self.rel_spawn) or self._read(self.rel_spawn)
            if data:
                out[self.rel_spawn], _n = spawner.remove_level_spawn(data, self.removed_spawn)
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
        if self.has_lvl:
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
        from ..core import export_base
        try:
            files = self.build()
            written = []
            man = export_base.Manifest(d) if os.path.isdir(d) or not os.path.exists(d) else None
            removed = [rel for rel, data in self.restore.items() if data is None and rel not in files]
            if self.base is not None and os.path.normcase(os.path.abspath(d)) != os.path.normcase(
                    os.path.abspath(self.base.disk or "")):
                removed = []                 # another folder: nothing of ours to take back there
            if man is not None:
                os.makedirs(d, exist_ok=True)
                man.before_write(files)
            for rel in removed:              # a file the game never had, written by an earlier export
                p = os.path.join(d, *rel.split("/"))
                if os.path.isfile(p):
                    os.remove(p)
                    written.append("− " + p)
            for rel, data in files.items():
                p = os.path.join(d, *rel.split("/"))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if self.bak.isChecked() and os.path.isfile(p) and not os.path.exists(p + ".bak"):
                    os.replace(p, p + ".bak")
                with open(p, "wb") as f:
                    f.write(data)
                written.append(p)
            if man is not None:
                man.after_write(files, removed)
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
        # the program reads the game through its file tree: the files just written (and the ones taken back) have
        # to be listed again there, and what it had read of them dropped - else it shows the level as it was
        par = self.parent()
        if par is not None and hasattr(par, "_refresh_written"):
            vpaths = [self.root + rel for rel in list(files) + list(removed)]   # the same files by the tree's path
            par._refresh_written([w[2:] if w.startswith("− ") else w for w in written], vpaths)
        QMessageBox.information(self, tr("exp.title"), tr("exp.done", files="\n".join(written)))
        self.accept()
