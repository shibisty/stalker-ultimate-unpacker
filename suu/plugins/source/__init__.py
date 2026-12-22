"""Valve's Source engines: Counter-Strike: Global Offensive (Source 1: VPK, BSP v21 maps, MDL models, VTF
textures; the game folder's csgo/) and Counter-Strike 2 (Source 2: game/csgo with pak01_dir.vpk, maps as
maps/<map>.vpk with world nodes, vmdl_c models, vmat_c / vtex_c). A map is shown whole and goes to S.T.A.L.K.E.R.
with its geometry, props, lights and sun (scene.py; our xrLC builds the light anew). After gmvjs packages/source1
and source2."""
import os
import re

from ...core.plugin_api import GamePlugin

LOCALES = {
    "ru": {"game.source": "Source: CS:GO и CS2 — VPK, карты BSP и VPK карт CS2, модели MDL/vmdl, текстуры VTF/vtex; перенос карт в S.T.A.L.K.E.R. (геометрия, пропсы, свет, солнце)",
           "src.title": "Карта CS:GO / CS2 → X-Ray",
           "src.info": "Карта станет сценой SDK в <игра>/rawdata (текстуры — в её gamedata, рельеф — бампами) и откроется в редакторе. При «В игру» наш xrLC посчитает солнце и лампы карты, построит AI-сетку от точек появления, добавит уровень в граф и выдаст билет. «Игра» вернёт к просмотру карты."},
    "uk": {"game.source": "Source: CS:GO і CS2 — VPK, карти BSP і VPK карт CS2, моделі MDL/vmdl, текстури VTF/vtex; перенесення карт у S.T.A.L.K.E.R. (геометрія, пропси, світло, сонце)",
           "src.title": "Карта CS:GO / CS2 → X-Ray",
           "src.info": "Карта стане сценою SDK у <гра>/rawdata (текстури — у її gamedata, рельєф — бампами) і відкриється в редакторі. Під час «У гру» наш xrLC порахує сонце й лампи карти, побудує AI-сітку від точок появи, додасть рівень у граф і видасть квиток. «Гра» поверне до перегляду карти."},
    "en": {"game.source": "Source: CS:GO and CS2 — VPK, BSP maps and CS2 map VPKs, MDL/vmdl models, VTF/vtex textures; maps into S.T.A.L.K.E.R. (geometry, props, light, sun)",
           "src.title": "CS:GO / CS2 map → X-Ray",
           "src.info": "The map becomes an SDK scene in <game>/rawdata (textures into its gamedata, relief as bumps) and opens in the editor. \"To the game\" has our xrLC compute the map's sun and lamps, grows the AI grid from the spawn points, adds the level to the graph and gives a ticket. \"Game\" goes back to viewing CS:GO."},
}


class SourcePlugin(GamePlugin):
    id = "source"
    title = "Counter-Strike (Source)"
    card = "game.source"
    games = {"csgo": "Counter-Strike: Global Offensive (Source)", "cs2": "Counter-Strike 2 (Source 2)"}
    locales = LOCALES
    level_prefix = "cs_"
    editor_keys = "src"
    model_exts = (".mdl", ".vmdl_c")

    @staticmethod
    def _root(vfs):
        return getattr(vfs, "source", "") or "" if vfs is not None else ""

    def _dir(self, vfs):
        from . import game
        return game.game_dir(self._root(vfs)) if vfs is not None else None

    def _dir2(self, vfs):
        from . import game2
        return game2.game_dir(self._root(vfs)) if vfs is not None else None

    @staticmethod
    def _game(handle):
        from . import game, game2
        return game2.game(handle["dir"]) if handle.get("s2") else game.game(handle["dir"])

    def mount(self, root):
        from . import game, game2, vpk
        out = []
        for d, label, paks in ((game.game_dir(root), "csgo", ("pak01_dir.vpk",)),
                               (game2.game_dir(root), "cs2", ("pak01_dir.vpk", "../core/pak01_dir.vpk"))):
            if d is None:
                continue
            for pk in paks:
                p = os.path.normpath(os.path.join(d, pk))
                if not os.path.isfile(p):
                    continue
                try:
                    arc = vpk.vfs_archive(p, "vpk", label)
                except (vpk.VPKError, OSError):
                    continue
                rel = os.path.relpath(os.path.dirname(p), root).replace("\\", "/")
                arc.prefix = "" if rel in (".", "") else rel.rstrip("/") + "/"
                out.append(arc)
        return out

    def skip_files(self, root):
        from . import game, game2
        out = set()
        d2 = game2.game_dir(root)
        for d in (game.game_dir(root), d2, os.path.join(os.path.dirname(d2), "core") if d2 else None):
            if d and os.path.isdir(d):
                out |= {os.path.join(d, f) for f in os.listdir(d) if re.match(r"^pak01_\d{3}\.vpk$", f)}
        return out

    def detect(self, vfs):
        return "csgo" if self._dir(vfs) else ("cs2" if self._dir2(vfs) else None)

    # ---- viewing
    @staticmethod
    def _rel_in(node, d):
        """a node's path inside the folder d (lower case, "/") or None"""
        if not d:
            return None
        disk = getattr(node, "disk", None)
        if disk:
            p = os.path.normcase(os.path.abspath(disk))
            base = os.path.normcase(os.path.abspath(d))
            if not p.startswith(base + os.sep):
                return None
            return os.path.relpath(p, base).replace("\\", "/").lower()
        arc = getattr(node, "archive", None)
        if getattr(arc, "kind", "") == "vpk":
            if os.path.normcase(os.path.dirname(os.path.abspath(getattr(arc, "path", "") or ""))) not in (
                    os.path.normcase(os.path.abspath(d)), os.path.normcase(os.path.join(os.path.dirname(os.path.abspath(d)), "core"))):
                return None
            return node.path[len(arc.prefix):].lower() if node.path.startswith(arc.prefix) else node.path.lower()
        return None

    def _rel(self, node, vfs):
        """(folder, path inside it, Source 2) of a node of either game"""
        d2 = self._dir2(vfs)
        r = self._rel_in(node, d2)
        if r is not None:
            return d2, r, True
        d = self._dir(vfs)
        return d, self._rel_in(node, d), False

    def level_of(self, node, vfs):
        if node.is_dir:
            return None
        low = node.name.lower()
        if not (low.endswith(".bsp") or low.endswith(".vpk")):
            return None
        d, rel, s2 = self._rel(node, vfs)
        if s2:
            m = re.match(r"^maps/([^/]+)\.vpk$", rel or "")
            if not m or m.group(1).endswith("_vanity"):
                return None
            return {"dir": d, "map": m.group(1), "s2": True}
        m = re.match(r"^maps/([^/]+)\.bsp$", rel or "")
        return {"dir": d, "map": m.group(1)} if m else None

    def resolver(self, d, vfs, s2=False):
        from . import game as G, game2 as G2
        g = G2.game(d) if s2 else G.game(d)
        pre = (G2.TEX_PREFIX if s2 else G.TEX_PREFIX).replace("\\", "/")

        def strip(name):
            n_ = name.replace("\\", "/").lower()
            return n_[len(pre):] if n_.startswith(pre) else n_

        def get(name):
            t = strip(name)
            for _ in range(4):
                if t in g.blends:             # the viewer shows a blend step with its nearer texture (fast)
                    a, b, r = g.blends[t]
                    t = a if r < 0.5 else b
                elif getattr(g, "derived", {}).get(t, ("",))[0] == "tint":
                    t = g.derived[t][1]       # and a tinted texture as it is
                else:
                    break
            return g.texture_dds(t)

        def node_of(name, ext=None):
            if vfs is None:
                return None
            rel = os.path.relpath(d, vfs.source).replace("\\", "/")
            base = "" if rel in (".", "") else rel + "/"
            t = strip(name)
            if s2:
                return vfs.find(base + (g.tex_path.get(t) or "materials/" + t + ".vtex") + "_c")
            return vfs.find(base + "materials/" + t + ".vtf")
        get.node = node_of
        get.prefetch = lambda names: None
        return get

    def load_level(self, handle, node, vfs, stage):
        from . import scene
        g = self._game(handle)
        stage(0, 2, handle["map"])
        r, start = scene.view_level(g, handle["map"], lambda i, n: stage(min(1 + i / max(n, 1), 1.99), 2, handle["map"]))
        if start is not None:
            r["start"] = start
        return r, self.resolver(handle["dir"], vfs, handle.get("s2", False))

    def level_rows(self, r):
        rows = [("format", r.get("format", "")), ("props", f"{r['props']} ({r['placed']} shown)")]
        if r.get("disp"):
            rows.append(("displacements", str(r["disp"])))
        return rows + [("lamps", str(r["lamps"]))]

    def load_model(self, node, data, vfs):
        low = node.name.lower()
        if not (low.endswith(".mdl") or low.endswith(".vmdl_c")):
            return None
        from . import scene
        d, rel, s2 = self._rel(node, vfs)
        if not d or not rel:
            return None
        g = self._game({"dir": d, "s2": s2})
        parts = g.model(rel)
        if not parts:
            raise ValueError("no geometry (or no .vvd / .vtx)" if not s2 else "no render meshes")
        meshes = []
        for p in parts:
            k = scene.kind_of(p["mat"])
            meshes.append({"pos": p["pos"], "nor": p["nor"], "uv": p["uv"], "idx": p["idx"],
                           "texture": g.tex_name(p["mat"]["texture"]),
                           "shader": "def_shaders\\def_aref" if k == "aref" else "default", "material": p["mat"]["name"]})
        return {"format": "Source 2 vmdl" if s2 else "Source MDL", "type": "static", "meshes": meshes, "bones": [],
                "motion_refs": [], "verts": sum(len(m["pos"]) for m in meshes),
                "tris": sum(len(m["idx"]) for m in meshes)}

    def model_resolver(self, node, vfs):
        low = node.name.lower()
        if low.endswith(".vmdl_c"):
            d = self._dir2(vfs)
            return self.resolver(d, vfs, True) if d else None
        d = self._dir(vfs)
        return self.resolver(d, vfs) if d and low.endswith(".mdl") else None

    def load_image(self, node, vfs):
        low = node.name.lower()
        if low.endswith(".vtex_c"):
            from . import vtex
            try:
                return vtex.to_dds(node.read())[0]
            except (vtex.VtexError, ValueError, IndexError, KeyError):
                return None
        if not low.endswith(".vtf"):
            return None
        from . import vtf
        try:
            return vtf.to_dds(node.read())
        except (vtf.VTFError, ValueError, IndexError):
            return None

    # ---- transfer
    def level_name(self, handle):
        pre = "cs2_" if handle.get("s2") else self.level_prefix
        return re.sub(r"[^0-9a-z_]+", "_", (pre + handle["map"]).lower())

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source):
        from . import scene
        return scene.to_sdk(self._game(handle), handle["map"], name, game_folder, target, progress, source=source)


PLUGIN = SourcePlugin()
