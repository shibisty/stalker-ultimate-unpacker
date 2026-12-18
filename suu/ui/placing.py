"""Placing objects on the open level: the spawner (spawn objects, from the game's all.spawn as templates) and the
library of static objects (rawdata/objects/*.object, SDK scenes only).

What was placed is kept in the source's save (.usave: "placed" -> level file -> [payload, name, matrix]) and comes back
when the level is opened again, until it is exported (compiled level: all.spawn and level.spawn) or saved (SDK scene:
spawn.part and scene_object.part). A mixin of MainWindow."""
import json
import os
import shutil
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
        self.spawner_panel.add_button(tr("af.button"), self._anomaly_field, tr("af.button_tip"))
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
            self.v_gl.zone_types = self._zone_types
            self.v_gl.spawn_info = self._spawn_info
            self.v_gl.duplicator = self._duplicate
            self.v_gl.creator = self._create        # (an SDK scene only: _create checks)
            self.v_gl.way_ops = self._way_op
            self.v_gl.brush_request = self._brush_request
            self.v_gl.brush_done = self._brush_done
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
        if self._place_ctx and self._place_ctx["kind"] == "sdk" and not self._place_ctx.get("ai_brushes"):
            self._place_ctx["ai_brushes"] = True
            self._load_ai_brushes()
            self._load_terrain()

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

    # ---- making lamps, glows, ways, restrictors in an SDK scene
    def _create(self, kind, pos):
        """A new lamp / glow / way (its first point) / space restrictor at pos. -> instance id or None"""
        from .glview import compose
        from ..core import zones
        g = self.v_gl
        if self._place_ctx is None or self._place_ctx["kind"] != "sdk":
            return None
        pos = np.asarray(pos, np.float64)
        if kind in ("ai_fill", "ai_erase"):
            M = compose(pos + [0.0, 1.0, 0.0], (0.0, 0.0, 0.0), np.array([10.0, 4.0, 10.0]))
            k = self._ai_brush(kind[3:], M)
            if k is not None:
                g.select(k)
                g.sceneEdited.emit()
            return k
        if kind == "graph_point":
            return self._new_graph_point(pos)
        if kind == "portal":
            return self._new_portal(pos)
        if kind == "restrictor":
            ids = self._place(["spawnv:space_restrictor"], point=pos + [0.0, 1.0, 0.0])
            if not ids:
                self.statusBar().showMessage(tr("mk.no_restrictor"), 8000)
            return ids[0] if ids else None
        names = {I.get("name") for I in g.instances()}
        groups = {I.get("group") for I in g.instances() if I.get("marker") == "way"}
        n = 1
        if kind == "way":
            while f"way_{n:04d}" in groups:
                n += 1
            wname = f"way_{n:04d}"
        else:
            while f"{kind}_new_{n}" in names:
                n += 1
        M = compose(pos + ([0.0, 2.5, 0.0] if kind in ("light", "glow") else [0.0, 0.0, 0.0]), (0.0, 0.0, 0.0), np.ones(3))
        I = {"kind": "sdk", "marker": kind, "matrix": M, "matrix0": M.copy(), "section": None, "visual": "", "textures": [],
             "pos_key": "position"}
        if kind == "light":
            I.update({"name": f"light_new_{n}", "part": "light.part",
                      "light": {"type": "1", "color": "1.000000,0.900000,0.700000,1.000000", "brightness": "1.000000",
                                "range": "8.000000", "light_flags": "3"}})
        elif kind == "glow":
            I.update({"name": f"glow_new_{n}", "part": "glow.part", "glow_radius": 1.0})
            gp = self._glow_defaults()
            I.update(gp)
        else:
            wi = {"name": wname, "section": None, "links": {}, "dirty": True}
            I.update({"name": f"{wname} · wp00", "part": "way.part", "group": wname, "way_info": wi, "wp": 0,
                      "wp_name": "wp00", "wp_flags": 0, "pos_key": "wp_0_pos"})
        ids = g.add_instances([(I, self._marker_meshes())])
        if not ids:
            return None
        k = ids[0]
        if kind == "light":                       # its range
            pv, nv, fv = zones.shape_mesh([("sphere", [0.0, 0.0, 0.0], 1.0)])
            M2 = np.eye(4)
            M2[:3, :3] *= 8.0
            M2[3, :3] = M[3, :3]
            J = {"kind": "lamp_range", "matrix": M2, "matrix0": M2.copy(), "name": I["name"], "visual": "", "textures": [],
                 "zone": "lamp", "owner_id": k, "zone_r": 8.0}
            r = g.add_instances([(J, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32), "idx": fv,
                                       "texture": "", "shader": "$zone:lamp"}])])
            if r:
                g.instance(k)["range_id"] = r[0]
        g.edited.add(k)
        g.update_export_btn()
        if self.outliner is not None:
            self.outliner.fill(g.instances())
        g.select(k)
        g.sceneEdited.emit()
        return k

    def _new_portal(self, pos):
        """A 3 x 3 m portal standing at pos, facing the camera; front: the sector of the nearest static object, back:
        the sector most objects are in (usually outdoors). Both can be changed in the inspector."""
        from ..core import sdk_scene
        g = self.v_gl
        cam = g.cams[g.act]
        _r, _u, fwd = g._cam_rot(cam)
        f = np.array([fwd[0], 0.0, fwd[2]])
        f = f / max(np.linalg.norm(f), 1e-9) if np.linalg.norm(f) > 1e-6 else np.array([0.0, 0.0, 1.0])
        side = np.cross([0.0, 1.0, 0.0], f)
        c = np.asarray(pos, np.float64) + [0.0, 1.5, 0.0]
        V = np.array([c - side * 1.5 + [0, 1.5, 0], c + side * 1.5 + [0, 1.5, 0], c + side * 1.5 - [0, 1.5, 0],
                      c - side * 1.5 - [0, 1.5, 0]])
        count, best, front = {}, None, None
        for I in g.instances():
            for nm in I.get("sectors") or ():
                count[nm] = count.get(nm, 0) + 1
            if I.get("sectors") and I.get("parts") and len(I["sectors"]) == 1:
                d = float(np.linalg.norm(np.asarray(I["matrix"], np.float64)[3, :3] - c))
                if best is None or d < best:
                    best, front = d, I["sectors"][0]
        back = max(count, key=count.get) if count else "sector_0"
        if front is None or front == back:
            front = next((n for n in g.sector_names() if n != back), back)
        tmp = []
        J = sdk_scene.add_portal(tmp, {}, V, front, back, "portal_new", None)
        meshes = [sdk_scene.portal_mesh(J["portal"]["local"])]
        J.pop("parts", None)
        J.pop("id", None)
        ids = g.add_instances([(J, meshes)])
        if not ids:
            return None
        g.edited.add(ids[0])
        g.update_export_btn()
        if self.outliner is not None:
            self.outliner.fill(g.instances())
        g.select(ids[0])
        g.sceneEdited.emit()
        return ids[0]

    def _new_graph_point(self, pos):
        """A graph point of the SDK scene, made after one the scene has (its spawn data: kind of place, version), with
        no link to another level. Saving appends it to spawn.part; "To the game" builds the level's part of the
        game graph again."""
        from .glview import compose
        g = self.v_gl
        tpl = next((I for I in g.instances() if I.get("group") == "graph_point" and I.get("spawndata")), None)
        if tpl is None:
            self.statusBar().showMessage(tr("mk.no_graph_point"), 8000)
            return None
        lvl = self._level_key().split(":", 1)[1]
        names = {I.get("name") for I in g.instances()}
        n = 1
        while f"{lvl}_graph_point_new_{n}" in names:
            n += 1
        name = f"{lvl}_graph_point_new_{n}"
        ids_ = []
        for I in g.instances():
            try:
                ids_.append(int((I.get("spawndata") or {}).get("000016", -1)))
            except ValueError:
                pass
        spd = dict(tpl["spawndata"])
        spd["000003"] = f'"{name}"'
        spd["000016"] = str(max(ids_ + [0]) + 1)
        spd["000018"] = spd["000019"] = '""'
        M = compose(np.asarray(pos, np.float64), (0.0, 0.0, 0.0), np.ones(3))
        I = {"kind": "sdk", "marker": "spawn", "matrix": M, "matrix0": M.copy(), "section": None, "visual": "",
             "textures": [], "part": "spawn.part", "pos_key": "position", "rot_key": "rotation", "group": "graph_point",
             "name": name, "spawndata": spd}
        ids = g.add_instances([(I, self._marker_meshes())])
        if not ids:
            return None
        g.edited.add(ids[0])
        g.update_export_btn()
        if self.outliner is not None:
            self.outliner.fill(g.instances())
        g.select(ids[0])
        g.sceneEdited.emit()
        return ids[0]

    def _ai_brush(self, mode, M):
        """An AI brush of the scene: a box (its scale is its size) where "To the game" grows the AI grid ("fill", from
        the nodes next to it, over what can be walked) or takes it out ("erase")."""
        from ..core import zones
        g = self.v_gl
        rows = np.vstack([np.eye(3), np.zeros(3)])
        pv, nv, fv = zones.shape_mesh([("box", rows)])
        n = 1 + sum(1 for I in g.instances() if I.get("kind") == "ai_brush")
        I = {"kind": "ai_brush", "mode": mode, "matrix": np.asarray(M, np.float64), "matrix0": np.asarray(M, np.float64).copy(),
             "name": f"AI {tr('mk.ai_' + mode).lower()} {n}", "visual": "", "textures": [], "zone": "ai_" + mode}
        ids = g.add_instances([(I, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32), "idx": fv,
                                     "texture": "", "shader": "$zone:ai_" + mode}])])
        if not ids:
            return None
        g.edited.add(ids[0])
        g.update_export_btn()
        if self.outliner is not None:
            self.outliner.fill(g.instances())
        return ids[0]

    # ---- terrain and grass
    def _terrain_file(self):
        p = self._ai_brush_file()
        return os.path.join(os.path.dirname(p), "suu_terrain.json") if p else None

    def _terrain_state(self):
        """{"grass": strokes, "areas": terrain strokes saved into the objects} for the export."""
        st = dict(getattr(self, "_terrain", None) or {})
        st["grass"] = list(self.v_gl.grass_strokes) if self.v_gl is not None else []
        return st

    def _load_terrain(self):
        path = self._terrain_file()
        self._terrain = {}
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self._terrain = json.load(f)
            except (OSError, ValueError):
                self._terrain = {}
        self.v_gl.grass_strokes = list(self._terrain.get("grass") or [])

    def _write_terrain(self):
        path = self._terrain_file()
        if not path:
            return None
        st = self._terrain_state()
        if not st.get("grass") and not st.get("areas") and not os.path.isfile(path):
            return None
        with open(path, "w", encoding="utf-8") as f:
            json.dump(st, f)
        return path

    def _details_source(self):
        """The game's level.details of the scene's level (where the grass map comes from)."""
        ctx = self._place_ctx
        twin = self._twin(ctx["node"]) if ctx else None
        if twin is None or twin.parent is None:
            return None
        n = self.vfs.find(twin.parent.path + "/level.details")
        return n.read() if n is not None and not n.is_dir else None

    def _brush_request(self, on):
        g = self.v_gl
        if not on:
            g.set_brush(None)
            g.show_overlay["grass"] = False
            g.update()
            return
        self._details = self._details_source()
        models = []
        if self._details:
            from ..core import details as det_mod
            try:
                c = det_mod._chunks(self._details)
                models = [(tr("br.model", n=i), i) for i, _b in enumerate(sorted(det_mod._chunks(c[1]).items()))]
            except Exception:  # noqa: BLE001
                models = []
        g.set_brush(True, models)
        self._grass_overlay()

    def _grass_overlay(self):
        """The grass map (2 x 2 m slots, greener = denser) over the view while the brush is on."""
        from ..core import terrain_edit
        g = self.v_gl
        det = getattr(self, "_details", None)
        if not det:
            return
        try:
            d2 = terrain_edit.apply_details(det, g.grass_strokes) if g.grass_strokes else det
            P, dens = terrain_edit.slot_points(d2)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 8000)
            return
        col = np.stack([0.2 + 0.3 * (1 - dens), 0.5 + 0.5 * dens, 0.2 + 0.1 * (1 - dens)], 1)
        g.set_overlay("grass", (P, col))
        g.show_overlay["grass"] = True
        g.update()

    def _brush_done(self, touched):
        if "grass" in touched:
            self._grass_overlay()
            try:
                self._write_terrain()
            except OSError:
                pass

    def _save_sculpt(self, inst):
        """Terrain strokes of the scene into its .object files (a .bak kept); the areas remembered for the grass and
        an AI brush made over them (the grid grown again on the new ground). -> saved paths"""
        from ..core import terrain_edit
        saved, areas = [], []
        raw = self._place_ctx["raw"] if self._place_ctx else None
        for I in inst:
            strokes = I.get("sculpt")
            if not strokes:
                continue
            n = self.vfs.find(raw + "objects/" + I["visual"] + ".object") if raw else None
            if n is None or not n.disk:
                continue
            data = terrain_edit.patch_object(n.read(), I["matrix"], strokes)
            if not os.path.exists(n.disk + ".bak"):
                shutil.copy2(n.disk, n.disk + ".bak")
            with open(n.disk, "wb") as f:
                f.write(data)
            saved.append(n.disk)
            areas += strokes
            I["sculpt"] = []
        if areas:
            self._terrain = dict(getattr(self, "_terrain", None) or {})
            self._terrain["areas"] = list(self._terrain.get("areas") or []) + areas
            from .glview import compose
            lo = np.min([np.asarray(a["at"]) - a["r"] for a in areas], 0)
            hi = np.max([np.asarray(a["at"]) + a["r"] for a in areas], 0)
            c = (lo + hi) / 2
            size = np.maximum(hi - lo, 1.0)
            size[1] = max(size[1], 20.0)
            k = self._ai_brush("refresh", compose(c, (0.0, 0.0, 0.0), size))
            if k is not None:
                self.v_gl.edited.discard(k)
            p = self._write_terrain()
            if p:
                saved.append(p)
        return saved

    def _ai_brush_file(self):
        ctx = self._place_ctx
        n = self.vfs.find(ctx["node"].path[:-len(".level")] + "/scene_object.part") if ctx else None
        return os.path.join(os.path.dirname(n.disk), "suu_ai.json") if n is not None and n.disk else None

    def _load_ai_brushes(self):
        """The scene's AI brushes from suu_ai.json next to its parts."""
        path = self._ai_brush_file()
        if not path or not os.path.isfile(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, ValueError):
            return
        for r in rows:
            k = self._ai_brush(r.get("mode", "fill"), np.array(r["matrix"], np.float64).reshape(4, 4))
            if k is not None:
                self.v_gl.edited.discard(k)
        self.v_gl.update_export_btn()

    def _save_ai_brushes(self):
        path = self._ai_brush_file()
        if not path:
            return None
        rows = [{"mode": I.get("mode", "fill"), "matrix": [round(float(x), 6) for x in np.asarray(I["matrix"]).reshape(-1)]}
                for I in self.v_gl.instances() if I.get("kind") == "ai_brush" and not I.get("deleted")]
        if not rows and not os.path.isfile(path):
            return None
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
        return path

    def _glow_defaults(self):
        """A new glow looks like the level's first one (its shader and texture), or the plain glow."""
        ctx = self._place_ctx
        try:
            from ..core import sdk as sdk_
            n = self.vfs.find(ctx["node"].path[:-len(".level")] + "/glow.part")
            if n is not None and not n.is_dir:
                for sect, o in sdk_.parse_ltx(n.read().decode("cp1251", "replace")).items():
                    if sect.startswith("object_") and o.get("texture_name"):
                        return {"glow_shader": o.get("shader_name", "effects\\glow"), "glow_texture": o["texture_name"],
                                "glow_radius": float(o.get("radius", 1) or 1)}
        except Exception:  # noqa: BLE001
            pass
        return {"glow_shader": "effects\\glow", "glow_texture": "glow\\glow_red"}

    def _way_op(self, op):
        """Way editing on the selected way points: "add" a point after the active one (linked from it, then it follows
        the mouse), "link" / "unlink" the selected points (each of the others -> the active one; unlink both ways).
        -> new instance id (add) or None"""
        from .glview import compose
        g = self.v_gl
        A = g.instance()
        if A is None or A.get("way_info") is None:
            return None
        wi = A["way_info"]
        if op == "add":
            idx = 1 + max(J["wp"] for J in g.instances() if J.get("way_info") is wi)
            p = np.asarray(A["matrix"], np.float64)[3, :3] + [1.5, 0.0, 0.0]
            M = compose(p, (0.0, 0.0, 0.0), np.ones(3))
            nm = f"wp{idx:02d}"
            I = {"kind": "sdk", "marker": "way", "matrix": M, "matrix0": M.copy(), "section": wi.get("section"),
                 "visual": "", "textures": [], "part": "way.part", "pos_key": f"wp_{idx}_pos", "name": f"{wi['name']} · {nm}",
                 "group": wi["name"], "way_info": wi, "wp": idx, "wp_name": nm, "wp_flags": 0}
            ids = g.add_instances([(I, self._marker_meshes())])
            if not ids:
                return None
            wi["links"].setdefault(A["wp"], []).append((idx, 1.0))
            wi["dirty"] = True
            g.edited.add(ids[0])
            if self.outliner is not None:
                self.outliner.fill(g.instances())
            g.sel_extra = set()
            g.select(ids[0])
            g.sceneEdited.emit()
            g._start_op("move")
            return ids[0]
        others = [g.instance(k) for k in g.selected()[1:]]
        others = [J for J in others if J is not None and J.get("way_info") is wi]
        if not others:
            self.statusBar().showMessage(tr("mk.same_way"), 6000)
            return None
        for J in others:
            a, b = J["wp"], A["wp"]
            if op == "link":
                if all(t != b for t, _w in wi["links"].get(a, [])):
                    wi["links"].setdefault(a, []).append((b, 1.0))
            else:
                wi["links"][a] = [(t, w) for t, w in wi["links"].get(a, []) if t != b]
                wi["links"][b] = [(t, w) for t, w in wi["links"].get(b, []) if t != a]
        wi["dirty"] = True
        g.edited.add(g.sel)
        g.update_export_btn()
        g.sceneEdited.emit()
        g.update()
        return None

    def _duplicate(self, ks):
        """Ctrl+D: copies of these instances where they stand (new objects of the level, like placed ones): models
        and statics of the SDK scene by their .object, spawn objects by their section (custom data and a zone's size
        and power carried over; a story id is unique, so not), placed ones as they were placed. Lamps, glows and way
        points are not copied (not yet). -> new ids"""
        g = self.v_gl
        ctx = self._place_ctx
        if ctx is None:
            return []
        payloads, mats, extras, skipped = [], [], [], 0
        for k in ks:
            I = g.instance(k)
            if I is None or I.get("deleted"):
                continue
            ex = {}
            if I.get("placed"):
                pl = I["placed"]
                payload = pl["payload"]
                if pl.get("custom") and not pl.get("az_tool"):
                    ex["custom"] = pl["custom"]
                if I.get("spawn_edit"):
                    ex["spawn_edit"] = {k_: v for k_, v in I["spawn_edit"].items() if k_ != "story"}
                if I.get("zone_edit"):
                    ex["zone_edit"] = dict(I["zone_edit"])
            elif I.get("kind") == "sdk" and not I.get("marker") and I.get("visual"):
                payload = "static:" + I["visual"]
            elif I.get("marker") == "spawn" or I.get("kind") == "spawn":
                payload = "spawnv:" + (I.get("group") or I.get("section") or "") + \
                    ("|" + I["visual"] if I.get("visual") else "")
                info = self._spawn_info(I) if I.get("kind") == "sdk" else None
                if info and info.get("custom"):
                    ex["spawn_edit"] = {"custom": info["custom"]}
                if I.get("zone") and I.get("shapes"):
                    ze = dict(I.get("zone_edit") or {})
                    zp = I.get("zone_props") or {}
                    for key in ("power", "count"):
                        if key in zp and key not in ze:
                            ze[key] = zp[key]
                    ze.pop("section0", None)
                    ex["zone_edit"] = ze
                    ex["src_r"] = float(I.get("zone_r", 0)) * float(ze.get("scale", 1.0))
            else:
                skipped += 1
                continue
            payloads.append(payload)
            mats.append(np.asarray(I["matrix"], np.float64).reshape(-1).tolist())
            extras.append(ex)
        if skipped:
            self.statusBar().showMessage(tr("sel.dup_skipped", n=skipped), 6000)
        if not payloads:
            return []
        ids = self._place(payloads, matrices=mats, quiet=True)
        out = []
        for k, ex in zip(ids, extras):
            J = g.instance(k)
            if J is None:
                continue
            if ex.get("src_r") and J.get("zone_r"):      # the zone as big as the one it was copied from
                ze = ex.setdefault("zone_edit", {})
                ze["scale"] = ex.pop("src_r") / float(J["zone_r"])
            ex.pop("src_r", None)
            if ex:
                self._apply_extra(k, ex)
            out.append(k)
        self._sync_placed()
        g.sceneEdited.emit()
        return out

    def _spawn_info(self, I):
        """A spawn object's section, custom data and story id for the inspector -> dict or None. Objects of an SDK
        scene: where the values are in its typed keys (from the game's packet of it), their values from the scene;
        placed ones: what they were given."""
        ctx = self._place_ctx
        if ctx is None or I.get("marker") != "spawn" and not (I.get("placed") and I["placed"]["payload"].startswith("spawn")):
            return None
        if I.get("placed"):
            e = self._entry_of(I["placed"]["payload"])
            se = I.get("spawn_edit") or {}
            return {"section": e["section"] if e else "", "custom": se.get("custom", I["placed"].get("custom") or ""),
                    "story": se.get("story"), "placed": True, "story_ok": True}
        if ctx["kind"] != "sdk":
            return None
        if I.get("spawn_props") is None:
            from ..core import spawner as sp_
            cache = ctx.setdefault("_spawn_objs", {})
            if not cache:
                read, _ls = self._vfs_io(ctx["game"])
                lvl = self._level_key().split(":", 1)[1]
                for rel in (f"levels/{lvl}/level.spawn", "spawns/all.spawn"):
                    data = read(rel)
                    if not data:
                        continue
                    objs = spawn.level_spawn(data) if rel.endswith("level.spawn") else spawn.all_spawn(data)
                    for o in objs:
                        cache.setdefault(o["name"], []).append((data, o))
                    if cache:
                        break
            p0 = np.asarray(I.get("matrix0", I["matrix"]), np.float64)[3, :3]
            cands = cache.get(I.get("name"), [])
            hit = next(((d, o) for d, o in cands if np.abs(np.asarray(o["pos"]) - p0).max() < 0.05), None) or \
                (cands[0] if len(cands) == 1 else None)
            I["spawn_props"] = (sp_.spawn_props(*hit) if hit else None) or {}
        pr = I["spawn_props"]
        if not pr:
            return {"section": I.get("group", ""), "custom": None, "story": None}
        spd = I.get("spawndata") or {}
        se = I.get("spawn_edit") or {}
        v = spd.get(f"{pr['ini_i'] + 1:06d}")
        custom = se.get("custom", v[1:-1] if v and len(v) >= 2 and v[0] == '"' else (v if v is not None else pr["custom"]))
        story = pr.get("story")
        if "story_i" in pr:
            sv = spd.get(f"{pr['story_i'] + 1:06d}")
            try:
                story = int(sv) if sv is not None else story
            except ValueError:
                pass
            story = None if story is None or story < 0 else story
        story = se.get("story", story)
        return {"section": I.get("group", ""), "custom": (custom or "").replace("\r\n", "\n"), "story": story,
                "story_ok": "story_i" in pr}

    def _zone_types(self, I):
        """The anomalies a zone can become: catalog sections whose template packet is of the zone's server class
        (same fields, so only the section in the packet changes). -> [(label, section)]"""
        from ..core import spawn_schema, zones
        ctx = self._place_ctx
        cat = self._catalogs.get(ctx["game"]) if ctx else None
        cls = I.get("zone_class") or (I.get("zone_props") or {}).get("cls")
        if cat is None or not cls:
            return []
        known = cat.__dict__.setdefault("_zone_cls", {})
        if not known:
            for e in cat.entries:
                sec = e["section"]
                if sec in known or e.get("visual") and e["group"] == "models" or \
                        zones.kind_of(sec, "") in ("restrictor", "anomal_zone"):
                    continue
                si, o = e["template"]
                if o["section"] != sec:                   # a template of another section: its class is a guess
                    continue
                try:
                    c, _v, shp, _ex = spawn_schema.classify(cat.sources[si][0], o["start"], o["end"], o["section"])
                except Exception:  # noqa: BLE001
                    continue
                if shp:
                    known[sec] = (c, e["label"])
            known.setdefault("", None)
        out = sorted(((lab, sec) for sec, v in known.items() if v and v[0] == cls for lab in [v[1]]),
                     key=lambda t: t[1])
        return out

    # ---- the anomaly field tool
    def _game_kind(self, game):
        """"cop" / "cs" / "soc" by the anomaly scripts the game has."""
        for rel, kind in (("scripts/bind_anomaly_field.script", "cop"), ("scripts/bind_anomaly_zone.script", "cs")):
            n = self.vfs.find(game + rel)
            if n is not None and not n.is_dir:
                return kind
        return "soc"

    def _anomaly_field(self):
        """Anomalies scattered around the middle of the view; in CS / CoP an anomal zone with artefact ways too."""
        from PyQt6.QtWidgets import QMessageBox
        from ..core import anomal_zone, zones
        from .glview import compose
        from .zone_tool import AnomalyFieldDialog
        ctx, g = self._place_ctx, self.v_gl
        cat = self._catalogs.get(ctx["game"]) if ctx else None
        if ctx is None or cat is None or g is None or g.mode != "fly":
            return
        game = self._game_kind(ctx["game"])
        anoms, arts = [], []
        for e in cat.entries:                    # by server class ($spawn folders differ between games)
            grp = spawner.group_of(e["class"])
            if e.get("visual") and e["group"] == "models":
                continue
            if grp == "anomalies" and zones.kind_of(e["section"], "") not in ("restrictor", "anomal_zone") \
                    and not e["section"].endswith(("_noart", "_test")):
                anoms.append((e["label"], e["section"]))
            elif grp == "artefacts" and not e["section"].startswith(("af_dummy", "af_quest")):
                arts.append((e["label"], e["section"]))
        if game != "soc" and cat.resolve("anomal_zone") is None:
            game = "soc"                         # no anomal zone in the game's spawn to copy
        lvl = self._level_key().split(":", 1)[1]
        n_ = 1 + sum(1 for I in g.instances() if I.get("placed") and I["placed"].get("az_tool"))
        dlg = AnomalyFieldDialog(sorted(set(anoms), key=lambda t: t[1]), sorted(set(arts), key=lambda t: t[1]), game,
                                 f"{lvl}_field_{n_}", self)
        if not dlg.exec():
            return
        v = dlg.values()
        rx, ry, rw, rh = g._rects()[g.act]
        center = g.drop_point(rx + rw / 2, ry + rh / 2)
        read, _ls = self._vfs_io(ctx["game"])
        try:
            from ..core import spawner as sp_
            ai, _ct = sp_._ai_and_cross(read, f"levels/{lvl}/")
            P = ai.positions()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, tr("af.title"), tr("af.no_ai", e=e))
            return
        spots = anomal_zone.scatter(P, center, v["radius"], v["count"], v["spacing"], v["seed"])
        if not spots:
            QMessageBox.warning(self, tr("af.title"), tr("af.no_room"))
            return
        import random
        rnd = random.Random(v["seed"])
        payloads, mats, names = [], [], []
        for i, (p, _node) in enumerate(spots):
            sec = rnd.choice(v["anomalies"])
            payloads.append("spawn:" + sec)
            mats.append(compose(np.asarray(p, np.float64), (rnd.uniform(-3.14, 3.14), 0.0, 0.0), np.ones(3)))
            names.append(f"{v['name']}_{sec}_{i:04d}")
        ids = self._place(payloads, matrices=mats, names=names, quiet=True)
        made = [g.instance(k)["placed"]["name"] for k in ids]
        if v["zone"]:
            way_names = [f"{v['name']}_af_way_{i + 1}" for i in range(v["ways"])]
            layers = None
            if v["layers"] > 1:
                layers = [[] for _ in range(v["layers"])]
                for i, nm in enumerate(made):
                    layers[i % v["layers"]].append(nm)
            custom = anomal_zone.make_custom(game, way_names, v["artefacts"], layers, v["max_artefacts"])
            c = np.asarray(center, np.float64)
            paths = anomal_zone.artefact_ways(P, c, v["radius"], v["ways"], v["seed"])
            tool = {"radius": v["radius"], "at": [float(x) for x in c],
                    "paths": [{"name": nm, "points": [[float(x) for x in (np.asarray(q) - c)] for q, _n in pts]}
                              for nm, pts in zip(way_names, paths)]}
            zk = self._place(["spawnv:anomal_zone"], matrices=[compose(c, (0.0, 0.0, 0.0), np.ones(3))],
                             names=[v["name"]], quiet=True)
            if zk:
                self._apply_extra(zk[0], {"custom": custom, "az_tool": tool})
                ids += zk
        if ids:
            g.select(ids[-1])
            self.statusBar().showMessage(tr("af.done", n=len(made), w=v["ways"] if v["zone"] else 0), 8000)
        self._sync_placed()
        g.sceneEdited.emit()

    def _apply_extra(self, k, x):
        """A placed object's own data back (from the tool or the save): custom data, the tool's artefact ways (drawn
        as way points), a zone's edit."""
        from ..core import anomal_zone, zones
        g = self.v_gl
        I = g.instance(k)
        if I is None:
            return
        if x.get("spawn_edit"):
            I["spawn_edit"] = dict(x["spawn_edit"])
        if x.get("custom"):
            I["placed"]["custom"] = x["custom"]
            I["custom"] = x["custom"]
            I["az"] = anomal_zone.load(x["custom"], lambda rel: None)
        if x.get("az_tool"):
            t = I["placed"]["az_tool"] = x["az_tool"]
            r0 = I["shapes"][0][2] if I.get("shapes") and I["shapes"][0][0] == "sphere" else 0
            ze = dict(x.get("zone_edit") or {})
            if r0 > 0 and "scale" not in ze:
                ze["scale"] = t["radius"] / r0
            x = dict(x, zone_edit=ze)
            self._way_markers(k)
        if x.get("zone_edit"):
            I["zone_edit"] = dict(x["zone_edit"])
            s_ = I["zone_edit"].get("scale")
            if s_ and I.get("shapes"):
                from .glview import compose, decompose
                pos, hpb, _s = decompose(I["matrix"])
                g.set_matrix(k, compose(pos, hpb, [s_] * 3), record=False)
            if I["zone_edit"].get("section") and I["zone_edit"]["section"] != I.get("group"):
                I["group"] = I["zone_edit"]["section"]
                kind = zones.kind_of(I["group"], "")
                if kind != I.get("zone"):
                    I["zone"] = kind
                    pv, nv, fv = zones.shape_mesh(I["shapes"])
                    g.replace_meshes(k, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32), "idx": fv,
                                          "texture": "", "shader": "$zone:" + kind}])

    def _way_markers(self, k):
        """The artefact ways of a zone made by the tool, as way points (not objects of their own: they follow the
        zone and are written with it)."""
        from .glview import compose
        g = self.v_gl
        I = g.instance(k)
        t = I["placed"]["az_tool"]
        c = np.asarray(I["matrix"], np.float64)[3, :3]
        items = []
        for p in t["paths"]:
            for i, off in enumerate(p["points"]):
                M = compose(c + np.asarray(off, np.float64), (0.0, 0.0, 0.0), np.ones(3))
                items.append(({"kind": "way_preview", "marker": "way", "name": f"{p['name']} · wp{i:02d}", "matrix": M,
                               "group": p["name"], "owner_id": k, "textures": []},
                              self._marker_meshes()))
        ids = g.add_instances(items)
        I["way_ids"] = ids
        t["at"] = [float(x) for x in c]

    def _follow_ways(self):
        """The tool's way points move with their zone."""
        from .glview import compose
        g = self.v_gl
        if g is None:
            return
        for I in self._placed_list():
            t = I["placed"].get("az_tool")
            if not t or not I.get("way_ids"):
                continue
            c = np.asarray(I["matrix"], np.float64)[3, :3]
            d = c - np.asarray(t["at"], np.float64)
            hide = bool(I.get("deleted") or I.get("hidden"))
            for k in I["way_ids"]:
                J = g.instance(k)
                if J is None:
                    continue
                if np.abs(d).max() > 1e-6:
                    p = np.asarray(J["matrix"], np.float64)[3, :3] + d
                    g.set_matrix(k, compose(p, (0.0, 0.0, 0.0), np.ones(3)), record=False)
                if bool(J.get("hidden")) != hide:
                    g.set_hidden([k], hide)
            t["at"] = [float(x) for x in c]

    def tool_paths(self):
        """Artefact ways of the zones placed with the tool, where their zone stands now: [{"name", "points": [pos]}]."""
        out = []
        for I in self._placed_list():
            t = I["placed"].get("az_tool")
            if not t or I.get("deleted"):
                continue
            c = np.asarray(I["matrix"], np.float64)[3, :3]
            for p in t["paths"]:
                out.append({"name": p["name"], "points": [c + np.asarray(o, np.float64) for o in p["points"]]})
        return out

    def _zone_of(self, e):
        """A catalog entry that is a zone (its template has shapes) -> (instance keys, meshes) or None."""
        from ..core import spawn_schema, zones
        ctx = self._place_ctx
        cat = self._catalogs.get(ctx["game"]) if ctx else None
        if cat is None:
            return None
        si, o = e["template"]
        buf = cat.sources[si][0]
        try:
            _c, _v, shapes, ex = spawn_schema.classify(buf, o["start"], o["end"], o["section"])
        except Exception:  # noqa: BLE001 - not a packet the schema knows
            return None
        shp = [("sphere", [float(c) for c in sh[1]], float(sh[2])) if sh[0] == 0 else
               ("box", np.asarray(sh[1], np.float64).reshape(4, 3)) for sh in shapes or []]
        if not shp:
            return None
        kind = zones.kind_of(e["section"], "")
        pv, nv, fv = zones.shape_mesh(shp)
        keys = {"zone": kind, "shapes": shp, "zone_r": zones.radius_of(shp), "zone_props": zones.info(ex),
                "zone_class": _c}
        return keys, [{"pos": pv, "nor": nv, "uv": np.zeros((len(pv), 2), np.float32), "idx": fv, "texture": "",
                       "shader": "$zone:" + kind}]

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
                zone = None if meshes else self._zone_of(e)
                if zone is not None:             # an anomaly, radiation ...: drawn by its shape, edited like one
                    I.update(zone[0])
                    meshes = zone[1]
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
        self._follow_ways()
        rows = []
        for I in self._placed_list():
            r = {"payload": I["placed"]["payload"], "name": I["placed"]["name"],
                 "matrix": [round(float(x), 6) for x in np.asarray(I["matrix"]).reshape(-1)]}
            extra = {k: I["placed"][k] for k in ("custom", "az_tool") if I["placed"].get(k)}
            if I.get("zone_edit"):
                extra["zone_edit"] = I["zone_edit"]
            if I.get("spawn_edit"):
                extra["spawn_edit"] = I["spawn_edit"]
            if extra:
                r["extra"] = extra
            rows.append(r)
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
            extra = {r["name"]: r["extra"] for r in rows if r.get("extra")}
            for k in ids:
                I = self.v_gl.instance(k)
                x = extra.get(I["placed"]["name"]) if I is not None else None
                if x:
                    self._apply_extra(k, x)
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
                               (float(hpb[1]), float(hpb[0]), float(hpb[2])), n0 + len(items), refs[i],
                               I["placed"].get("custom"))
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
                pk, _up = cat.build(e, I["placed"]["name"], tuple(map(float, pos)), (float(hpb[1]), float(hpb[0]), float(hpb[2])),
                                    custom=I["placed"].get("custom"))
                section = e["section"]
                if I.get("spawn_edit"):         # its custom data, story id
                    pk = spawner.edit_packet(pk, I["spawn_edit"])
                if I.get("zone_edit"):          # a placed zone resized, its power or type changed
                    from ..core import zones
                    ze = I["zone_edit"]
                    pk = spawner.zone_packet(pk, ze, zones.scaled(I["shapes"], ze.get("scale", 1.0)) if I.get("shapes") else [])
                    section = ze.get("section") or section
                sect = f"object_{counts['spawn.part']}"
                counts["spawn.part"] += 1
                new["spawn.part"].append(spawner.sdk_sections(pk, sect, section))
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
        ways = [p for I in placed if not I["placed"].get("saved") and I["placed"]["name"] not in in_parts
                for p in ([] if not I["placed"].get("az_tool") else self._tool_paths_of(I))]
        if ways:                                  # the tool's artefact ways: way.part objects
            from ..core import decompile_parts as dp
            t = part_texts.get("way.part") or ""
            have = {o.get("name") for o in (sdk.parse_ltx(t) if t else {}).values()}
            n0 = max([int(k.split("_")[1]) for k in (sdk.parse_ltx(t) if t else {}) if k.startswith("object_")
                      and k.count("_") == 1 and k.split("_")[1].isdigit()] + [-1]) + 1
            texts = []
            for i, p in enumerate(w for w in ways if w["name"] not in have):
                m = len(p["points"])
                M = sdk.Ltx()
                dp.way_object(M, f"object_{n0 + i}", {
                    "name": p["name"], "ids": list(range(m)),
                    "points": [(f"wp{j:02d}", tuple(map(float, q)), 0, 0, 0) for j, q in enumerate(p["points"])],
                    "edges": [(j, (j + 1) % m, 1.0) for j in range(m)] if m > 1 else []})
                texts.append(M.text())
            if texts:
                new["way.part"] = texts
        out = {p: spawner.append_spawn_part(part_texts.get(p) or "", texts) for p, texts in new.items() if texts}
        return out, done

    def _tool_paths_of(self, I):
        t = I["placed"]["az_tool"]
        c = np.asarray(I["matrix"], np.float64)[3, :3]
        return [{"name": p["name"], "points": [c + np.asarray(o, np.float64) for o in p["points"]]} for p in t["paths"]]

    def placed_saved(self, done):
        """After the SDK scene was saved: the placed objects are ordinary objects of their parts now."""
        for I, sect, part in done:
            I["placed"]["saved"] = True        # in the scene now; still listed for the compiled level's export
            I["section"] = sect
            if part == "scene_object.part":
                I.pop("part", None)
        self._sync_placed()

