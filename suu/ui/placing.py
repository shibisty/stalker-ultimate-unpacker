"""Placing objects on the open level: the spawner (spawn objects, from the game's all.spawn as templates) and the
library of static objects (rawdata/objects/*.object, SDK scenes only).

What was placed is kept in the source's save (.usave: "placed" -> level file -> [payload, name, matrix]) and comes back
when the level is opened again, until it is exported (compiled level: all.spawn and level.spawn) or saved (SDK scene:
spawn.part and scene_object.part). A mixin of MainWindow."""
import time

import numpy as np

from ..core import spawn, spawner
from .i18n import tr

GROUP_KEYS = {"weapons", "ammo", "artefacts", "outfits", "food", "explosives", "devices", "stalkers", "monsters",
              "anomalies", "restrictors", "objects", "models", "other"}


class PlacingMixin:
    # ---- panels
    def _build_place_docks(self):
        from .place_panels import PlaceList
        self.spawner_panel = PlaceList(tr("pl.spawn_filter"), tr("pl.place"), tr("pl.spawn_note"))
        self.spawner_panel.placeRequested.connect(lambda rows: self._place(rows))
        self.zones.add("spawner", self.spawner_panel, tr("dock.spawner"))
        self.library_panel = PlaceList(tr("pl.lib_filter"), tr("pl.place"), tr("pl.lib_note"))
        self.library_panel.placeRequested.connect(lambda rows: self._place(rows))
        self.spawner_panel.previewRequested.connect(lambda pl: self._preview_place(self.spawner_panel, pl))
        self.library_panel.previewRequested.connect(lambda pl: self._preview_place(self.library_panel, pl))
        self.zones.add("library", self.library_panel, tr("dock.library"))
        self._place_ctx = None
        if not hasattr(self, "_catalogs"):
            self._catalogs, self._libraries = {}, {}
        if self.v_gl:
            self.v_gl.placeRequested.connect(lambda payload, p: self._place([payload], p))
            self.v_gl.placedChanged.connect(self._placed_changed)
            self.v_gl.sceneEdited.connect(self._sync_placed)

    def _vfs_io(self, root):
        vfs = self.vfs

        def read(rel):
            n = vfs.find(root + rel)
            return n.read() if n is not None and not n.is_dir else None

        def listdir(rel):
            n = vfs.find((root + rel).rstrip("/")) if (root + rel).strip("/") else vfs.root
            if n is None or not n.is_dir:
                return []
            n.ensure_listed()
            return [c.name for c in n.sorted_children()]
        return read, listdir

    def _set_place_ctx(self, kind=None, node=None):
        """kind: "compiled" / "sdk" / None (not a level): what the panels can do now."""
        if kind is None:
            self._place_ctx = None
            self.spawner_panel.set_enabled(False, tr("pl.no_level"))
            self.library_panel.set_enabled(False, tr("pl.no_level"))
            return
        if kind == "compiled":
            game = self._gamedata_root(node.path)
            raw = None
        else:
            raw = self._raw_root(node.path)
            game = (raw[:-len("rawdata/")] if raw.lower().endswith("rawdata/") else "") + "gamedata/"
        self._place_ctx = {"kind": kind, "node": node, "game": game, "raw": raw}
        self.spawner_panel.set_enabled(False, tr("pl.loading"))
        self._load_catalog(game, node if kind == "compiled" else None)
        if kind == "sdk":
            self.library_panel.set_enabled(False, tr("pl.loading"))
            self._load_library(raw)
        else:
            self.library_panel.set_groups({}, "")
            self.library_panel.set_enabled(False, tr("pl.lib_sdk_only"))

    def _load_catalog(self, game, level_node):
        ctx = self._place_ctx
        cat = self._catalogs.get(game)
        if cat is not None:
            self._catalog_ready(ctx, cat)
            return
        read, listdir = self._vfs_io(game)
        lang = "rus" if self.settings.value("lang", "en") in ("ru", "uk") else "eng"
        extra = []
        if level_node is not None:
            sp = self.vfs.find(level_node.path + ".spawn")
            if sp is not None:
                extra.append(sp)

        def work():
            return spawner.Catalog(read, listdir, lang, [n.read() for n in extra])

        def done(r):
            if isinstance(r, Exception):
                self.spawner_panel.set_enabled(False, tr("pl.failed", e=r))
                return
            self._catalogs[game] = r
            self._catalog_ready(ctx, r)
        self._run_bg(work, done)

    def _catalog_ready(self, ctx, cat):
        if ctx is not self._place_ctx or ctx is None:
            return
        groups = {}
        for e in cat.entries:
            title = tr("pl.g_" + e["group"]) if e["group"] in GROUP_KEYS else e["group"].replace("_", " ").capitalize()
            tip = f"{e['section']}  ({e['class']})" + (f"\n{e['visual']}" if e.get("visual") else "")
            groups.setdefault(title, []).append((e["label"] if e["label"] != e["section"] else e["section"],
                                                 "spawn:" + e["key"], tip))
        if not cat.entries:
            why = tr("pl.no_templates") if cat.cfg.files else tr("pl.no_config")
        else:
            why = tr("pl.count", n=len(cat.entries))
        self.spawner_panel.set_groups(groups, why)
        self.spawner_panel.set_enabled(bool(cat.entries))
        self._restore_placed()

    def _load_library(self, raw):
        ctx = self._place_ctx
        lib = self._libraries.get(raw)
        if lib is not None:
            self._library_ready(ctx, lib)
            return
        vfs = self.vfs

        def work():
            base = vfs.find(raw + "objects")
            out = []
            if base is None or not base.is_dir:
                return out
            todo = [(base, "")]
            while todo:
                n, rel = todo.pop()
                n.ensure_listed()
                for c in n.sorted_children():
                    if c.is_dir:
                        todo.append((c, rel + c.name + "/"))
                    elif c.name.lower().endswith(".object"):
                        out.append(rel + c.name[:-7])
            out.sort()
            labels = {}
            from ..core import sdk
            for ref in out:                     # props of decompiled levels: named after what they are made of
                if "/mu/" not in ref.lower():
                    continue
                n = vfs.find(raw + "objects/" + ref + ".object")
                try:
                    ob = sdk.read_object(n.read())
                except Exception:  # noqa: BLE001
                    continue
                weight = {}
                for m in ob["meshes"]:
                    for si, cnt in zip(*np.unique(m["surface"], return_counts=True)):
                        if int(si) < len(ob["surfaces"]):
                            t = ob["surfaces"][int(si)].get("texture", "").replace("\\", "/").split("/")[-1]
                            weight[t] = weight.get(t, 0) + int(cnt)
                if weight:
                    labels[ref] = max(weight, key=weight.get)
            return {"refs": out, "labels": labels}

        def done(r):
            if isinstance(r, Exception):
                self.library_panel.set_enabled(False, tr("pl.failed", e=r))
                return
            self._libraries[raw] = r
            self._library_ready(ctx, r)
        self._run_bg(work, done)

    def _library_ready(self, ctx, lib):
        """The library by what it holds: props of levels first (named after their main texture), the game's own
        objects by folder, then detail models and, last, the pieces the level's geometry was cut into."""
        if ctx is not self._place_ctx or ctx is None:
            return
        refs, labels = lib["refs"], lib["labels"]
        props, game, details, pieces = [], {}, [], []
        for ref in refs:
            parts = ref.split("/")
            low = ref.lower()
            if low.startswith("levels/") and "/mu/" in low:
                lab = labels.get(ref) or parts[-1]
                props.append((f"{lab}  · {parts[1]} {parts[-1].rsplit('_', 1)[-1]}", "static:" + ref, ref))
            elif low.startswith("levels/") and "/details/" in low:
                details.append((f"{parts[-1]}  · {parts[1]}", "static:" + ref, ref))
            elif low.startswith("levels/"):
                short = parts[-1][len(parts[1]) + 1:] if parts[-1].lower().startswith(parts[1].lower() + "_") else parts[-1]
                pieces.append((f"{short}  · {parts[1]}", "static:" + ref, ref))
            else:
                title = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else tr("pl.g_other"))
                game.setdefault(title, []).append((parts[-1], "static:" + ref, ref))
        groups = []
        if props:
            groups.append((tr("pl.lib_props"), props))
        groups += sorted(game.items(), key=lambda kv: kv[0].lower())
        if details:
            groups.append((tr("pl.lib_details"), details))
        if pieces:
            groups.append((tr("pl.lib_pieces"), pieces))
        self.library_panel.set_groups(groups, tr("pl.lib_count", n=len(refs)) if refs else tr("pl.lib_empty"))
        self.library_panel.set_enabled(bool(refs))

    def _preview_place(self, panel, payload):
        """The model of a row for the panel's preview, read in a worker (kept once read)."""
        ctx = self._place_ctx
        if ctx is None:
            panel.show_preview(payload, None)
            return
        cache = self.__dict__.setdefault("_preview_cache", {})
        if payload in cache:
            panel.show_preview(payload, *cache[payload])
            return
        kind, _, key = payload.partition(":")
        vfs = self.vfs

        def work():
            from ..core import sdk, sdk_scene
            if kind == "static":
                n = vfs.find(ctx["raw"] + "objects/" + key + ".object")
                ms = sdk_scene.object_meshes(sdk.read_object(n.read())) if n is not None else None
                return ms, key.split("/")[-1]
            e = self._entry_of(payload)
            if e is None:
                return None, ""
            vis = e.get("visual") or spawn.visual_of(e["template"][1], lambda v: vfs.find(ctx["game"] + "meshes/" + v) is not None)
            return (self._meshes_of_model(ctx["game"], vis) if vis else None), (vis or e["section"]).replace("\\", "/")

        def done(r):
            if isinstance(r, Exception):
                r = (None, str(r))
            cache[payload] = r
            panel.show_preview(payload, *r)
        self._run_bg(work, done)

    # ---- placing
    def _meshes_of_model(self, game, visual):
        """meshes/<visual>.ogf -> its meshes, or None."""
        from ..core import ogf
        v = visual.replace("\\", "/").strip("/")
        v = v[:-4] if v.lower().endswith(".ogf") else v
        n = self.vfs.find(game + "meshes/" + v + ".ogf")
        if n is None or n.is_dir:
            return None
        try:
            return ogf.parse(n.read())["meshes"]
        except Exception:  # noqa: BLE001
            return None

    def _marker_meshes(self):
        return [{"pos": self.MARKER[0], "nor": self.MARKER[0] * 2, "uv": np.zeros((8, 2), np.float32),
                 "idx": self.MARKER[1], "texture": "", "shader": "marker"}]

    def _place(self, payloads, point=None, matrices=None, names=None, quiet=False):
        """Put the rows on the level: at point (a drop), or in front of the camera; matrices/names: put back from
        the save. -> ids of the new instances."""
        from .glview import compose
        ctx, g = self._place_ctx, self.v_gl
        if ctx is None or g is None or g.mode != "fly":
            return []
        if point is None and matrices is None:
            rx, ry, rw, rh = g._rects()[g.act]
            point = g.drop_point(rx + rw / 2, ry + rh / 2)
        items = []
        for i, payload in enumerate(payloads):
            kind, _, key = payload.partition(":")
            M = np.array(matrices[i], np.float64).reshape(4, 4) if matrices else \
                compose(np.asarray(point, np.float64) + np.array([1.5 * i, 0, 0]), (0.0, 0.0, 0.0), np.ones(3))
            if kind in ("spawn", "spawnv"):
                e = self._entry_of(payload)
                if e is None:
                    continue
                name = names[i] if names else spawner.new_name(e["section"])
                si, tpl = e["template"]
                vis = e.get("visual") or spawn.visual_of(tpl, lambda v: self.vfs.find(ctx["game"] + "meshes/" + v) is not None)
                meshes = self._meshes_of_model(ctx["game"], vis) if vis else None
                I = {"placed": {"payload": payload, "name": name}, "name": name, "matrix": M, "matrix0": M.copy(),
                     "visual": vis if meshes else None, "group": e["section"]}
                if ctx["kind"] == "compiled":
                    I.update({"kind": "spawn", "section": e["section"], "obj": None})
                else:
                    I.update({"kind": "sdk", "marker": "spawn", "section": "placed:" + name, "part": "spawn.part",
                              "pos_key": "position", "rot_key": "rotation", "textures": []})
                items.append((I, meshes or self._marker_meshes()))
            elif kind == "static" and ctx["kind"] == "sdk":
                from ..core import sdk, sdk_scene
                n = self.vfs.find(ctx["raw"] + "objects/" + key + ".object")
                try:
                    meshes = sdk_scene.object_meshes(sdk.read_object(n.read())) if n is not None else None
                except Exception:  # noqa: BLE001
                    meshes = None
                if not meshes:
                    continue
                name = names[i] if names else key.split("/")[-1] + time.strftime("_%H%M%S")
                I = {"placed": {"payload": payload, "name": name}, "kind": "sdk", "name": name, "matrix": M,
                     "matrix0": M.copy(), "section": "placed:" + name, "visual": key, "textures": []}
                items.append((I, meshes))
        ids = g.add_instances(items)
        for k in ids:
            g.edited.add(k)
        g.update_export_btn()
        if ids:
            if self.outliner is not None:
                self.outliner.fill(g.instances())
                self._scene_shown(True)
            if not quiet:
                g.select(ids[-1])
                self.statusBar().showMessage(tr("pl.placed", n=len(ids)), 6000)
            self._sync_placed()
            g.sceneEdited.emit()
        return ids

    def _entry_of(self, payload):
        """spawn:<catalog key> or spawnv:<section>|<model> (an object of the SDK scene) -> catalog entry or None."""
        ctx = self._place_ctx
        cat = self._catalogs.get(ctx["game"]) if ctx else None
        if cat is None:
            return None
        kind, _, key = payload.partition(":")
        if kind == "spawn":
            return cat.entry(key)
        section, _, visual = key.partition("|")
        return cat.resolve(section, visual or None)

    def _level_key(self, ctx=None):
        """Placed objects belong to the level, not to its form: the compiled level and its SDK scene share them."""
        ctx = ctx or self._place_ctx
        n = ctx["node"]
        name = n.name[:-len(".level")] if ctx["kind"] == "sdk" else (n.parent.name if n.parent is not None else n.name)
        return "level:" + name.lower()

    def _placed_changed(self):
        if self.outliner is not None:
            self.outliner.fill(self.v_gl.instances())
        self._sync_placed()

    def _placed_list(self):
        return [I for I in self.v_gl.instances() if I.get("placed") and not I.get("deleted")]

    def _sync_placed(self):
        """The placed objects with their places -> the save."""
        ctx = self._place_ctx
        if ctx is None or self.save_source is None or getattr(self, "_restoring_placed", False):
            return
        rows = [{"payload": I["placed"]["payload"], "name": I["placed"]["name"],
                 "matrix": [round(float(x), 6) for x in np.asarray(I["matrix"]).reshape(-1)]} for I in self._placed_list()]
        allp = self.save.setdefault("placed", {})
        key = self._level_key()
        keep = []
        if ctx["kind"] == "compiled":        # the scene's static objects are not on the compiled level: kept as they are
            keep = [r for r in allp.get(key) or [] if r["payload"].startswith("static:")]
        allp.pop(ctx["node"].path, None)
        if rows or keep:
            allp[key] = rows + keep
        else:
            allp.pop(key, None)
        self._write_save()

    def _restore_placed(self):
        """Objects placed in an earlier session, once the catalog is there (only once per level shown)."""
        ctx = self._place_ctx
        if ctx is None or ctx.get("restored"):
            return
        ctx["restored"] = True
        allp = self.save.get("placed") or {}
        rows = list(allp.get(self._level_key()) or [])
        for old in (ctx["node"].path, getattr(self._twin(ctx["node"]), "path", None)):   # saves of the previous version
            rows += [r for r in allp.get(old) or [] if r["name"] not in {x["name"] for x in rows}]
        if ctx["kind"] == "compiled":
            rows = [r for r in rows if not r["payload"].startswith("static:")]
            rows += self._scene_spawns_missing(ctx, {r["name"] for r in rows})
        if not rows:
            return
        have = {I.get("name") for I in self.v_gl.instances() if not I.get("placed")}
        rows = [r for r in rows if r["name"] not in have]          # already in the files: exported or saved
        self._restoring_placed = True
        try:
            ids = self._place([r["payload"] for r in rows], matrices=[r["matrix"] for r in rows],
                              names=[r["name"] for r in rows], quiet=True)
        finally:
            self._restoring_placed = False
        self._sync_placed()
        if ids:
            self.statusBar().showMessage(tr("pl.restored", n=len(ids)), 8000)

    def _scene_spawns_missing(self, ctx, known):
        """Compiled level: spawn objects of its SDK scene (spawn.part) that the level does not have yet - put there
        in the SDK, or placed and saved there - as rows to place (the export then writes them)."""
        from ..core import sdk, sdk_scene
        from .glview import compose
        twin = self._twin(ctx["node"])
        if twin is None:
            return []
        part = self.vfs.find(twin.path[:-len(".level")] + "/spawn.part")
        if part is None or part.is_dir:
            return []
        try:
            ltx = sdk.parse_ltx(part.read().decode("cp1251", "replace"))
        except Exception:  # noqa: BLE001
            return []
        have = {I.get("name") for I in self.v_gl.instances()} | set(known)
        out = []
        for sect, o in ltx.items():
            if not sect.startswith("object_") or sect.count("_") != 1 or "position" not in o:
                continue
            name = o.get("name", "")
            section = ltx.get(sect + "_spawndata", {}).get("name", "")
            if not name or name in have or not section or section == "graph_point":
                continue
            vis = next((v for v in sdk_scene.spawn_strings(ltx, sect) if "\\" in v and " " not in v), "")
            payload = "spawnv:" + section + ("|" + vis if vis else "")
            if self._entry_of(payload) is None:
                continue
            pos = [float(x) for x in o["position"].split(",")]
            rot = [float(x) for x in o.get("rotation", "0,0,0").split(",")]
            M = compose(np.asarray(pos, np.float64), (rot[1], rot[0], rot[2]), np.ones(3))
            out.append({"payload": payload, "name": name, "matrix": M.reshape(-1).tolist(), "from_scene": True})
        return out

    # ---- writing
    def placed_spawn_packets(self, read, all_data, level_dir):
        """Compiled level: the placed spawn objects not yet in all.spawn -> (new all.spawn, [packets]) or None."""
        ctx = self._place_ctx
        placed = [I for I in self._placed_list() if I["placed"]["payload"].startswith("spawn")]
        if ctx is None or not placed or all_data is None:
            return None
        from .glview import decompose
        cat = self._catalogs.get(ctx["game"])
        have = {o["name"] for o in spawn.all_spawn(all_data)}
        todo = [I for I in placed if I["placed"]["name"] not in have]
        if not todo or cat is None:
            return None
        poses = [decompose(I["matrix"]) for I in todo]
        refs = spawner.level_refs(read, level_dir, [p[0] for p in poses])
        n0 = spawner.all_spawn_count(all_data)
        items = []
        for i, (I, (pos, hpb, _s)) in enumerate(zip(todo, poses)):
            e = self._entry_of(I["placed"]["payload"])
            if e is None:
                continue
            pk, up = cat.build(e, I["placed"]["name"], tuple(map(float, pos)),
                               (float(hpb[1]), float(hpb[0]), float(hpb[2])), n0 + len(items), refs[i])
            items.append((pk, up))
        return spawner.append_all_spawn(all_data, items), [pk for pk, _ in items]

    def placed_sdk_texts(self, part_texts):
        """SDK scene: the placed objects -> {part name: new text} (spawn.part, scene_object.part)."""
        from ..core import sdk
        from .glview import decompose
        ctx = self._place_ctx
        placed = self._placed_list()
        if ctx is None or not placed:
            return {}, []
        cat = self._catalogs.get(ctx["game"])
        new = {"spawn.part": [], "scene_object.part": []}
        counts = {}
        for part in new:
            t = part_texts.get(part) or ""
            ltx = sdk.parse_ltx(t) if t else {}
            counts[part] = max([int(k.split("_")[1]) for k in ltx if k.startswith("object_") and k.count("_") == 1
                                and k.split("_")[1].isdigit()] + [-1]) + 1
        done = []
        in_parts = set()
        for t in part_texts.values():
            for sect, o in (sdk.parse_ltx(t) if t else {}).items():
                if sect.startswith("object_") and sect.count("_") == 1:
                    in_parts.add(o.get("name", ""))
        for I in placed:
            if I["placed"].get("saved") or I["placed"]["name"] in in_parts:
                continue                       # already in the part (moves go there like any object's)
            kind, _, key = I["placed"]["payload"].partition(":")
            pos, hpb, scale = decompose(I["matrix"])
            if kind in ("spawn", "spawnv"):
                e = self._entry_of(I["placed"]["payload"]) if cat else None
                if e is None:
                    continue
                pk, _up = cat.build(e, I["placed"]["name"], tuple(map(float, pos)), (float(hpb[1]), float(hpb[0]), float(hpb[2])))
                sect = f"object_{counts['spawn.part']}"
                counts["spawn.part"] += 1
                new["spawn.part"].append(spawner.sdk_sections(pk, sect, e["section"]))
                done.append((I, sect, "spawn.part"))
            else:
                L = sdk.Ltx()
                sect = f"object_{counts['scene_object.part']}"
                counts["scene_object.part"] += 1
                for k, v in (("clsid", 2), ("co_flags", 0), ("name", I["placed"]["name"]), ("position", sdk.fvec(pos)),
                             ("rotation", sdk.fvec((hpb[1], hpb[0], hpb[2]))), ("scale", sdk.fvec(scale)),
                             ("version", 0x12), ("reference_name", key.replace("/", "\\")), ("flags", 0)):
                    L.w(sect, k, v)
                new["scene_object.part"].append(L.text())
                done.append((I, sect, "scene_object.part"))
        out = {p: spawner.append_spawn_part(part_texts.get(p) or "", texts) for p, texts in new.items() if texts}
        return out, done

    def placed_saved(self, done):
        """After the SDK scene was saved: the placed objects are ordinary objects of their parts now."""
        for I, sect, part in done:
            I["placed"]["saved"] = True        # in the scene now; still listed for the compiled level's export
            I["section"] = sect
            if part == "scene_object.part":
                I.pop("part", None)
        self._sync_placed()

