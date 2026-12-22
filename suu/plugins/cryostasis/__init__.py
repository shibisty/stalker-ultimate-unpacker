"""Cryostasis: Sleep of Reason / Анабиоз: Сон разума (Action Forms, AtmosFear engine), after gmvjs
packages/atmosfear. The game keeps loose files in Data/ (no archives): levels are Areas/<level>/Sectors/*.csf
(geometry, entities, emitters), models Models/**.cmf, materials Scripts/description/Materials. A level is shown
whole and goes to S.T.A.L.K.E.R. with its rooms, props and lamps (scene.py; the light is built by our xrLC - the
game bakes none)."""
import os
import re

from ...core.plugin_api import GamePlugin

LOCALES = {
    "ru": {"game.cryostasis": "AtmosFear: папка Data — уровни (Areas/<уровень>/<уровень>.map), модели .cmf, текстуры; перенос уровней в S.T.A.L.K.E.R. (геометрия, пропсы, свет, люди, собаки)",
           "cr.title": "Уровень Анабиоза → X-Ray",
           "cr.info": "Уровень станет сценой SDK в <игра>/rawdata (текстуры — в её gamedata) и откроется в редакторе. Свет в Анабиозе не запечён: при «В игру» наш xrLC посчитает свет ламп и прожекторов уровня, построит AI-сетку, расставит людей (обезумевший экипаж — враждебные зомбированные), собак, лампы, добавит уровень в граф и выдаст билет. «Игра» вернёт к просмотру Анабиоза."},
    "uk": {"game.cryostasis": "AtmosFear: тека Data — рівні (Areas/<рівень>/<рівень>.map), моделі .cmf, текстури; перенесення рівнів у S.T.A.L.K.E.R. (геометрія, пропси, світло, люди, собаки)",
           "cr.title": "Рівень Анабіозу → X-Ray",
           "cr.info": "Рівень стане сценою SDK у <гра>/rawdata (текстури — у її gamedata) і відкриється в редакторі. Світло в Анабіозі не запечене: під час «У гру» наш xrLC порахує світло ламп і прожекторів рівня, побудує AI-сітку, розставить людей (збожеволілий екіпаж — ворожі зомбовані), собак, лампи, додасть рівень у граф і видасть квиток. «Гра» поверне до перегляду Анабіозу."},
    "en": {"game.cryostasis": "AtmosFear: the Data folder — levels (Areas/<level>/<level>.map), .cmf models, textures; levels into S.T.A.L.K.E.R. (geometry, props, light, people, dogs)",
           "cr.title": "Cryostasis level → X-Ray",
           "cr.info": "The level becomes an SDK scene in <game>/rawdata (textures into its gamedata) and opens in the editor. Cryostasis bakes no light: \"To the game\" has our xrLC light it with the level's lamps and projectors, grows the AI grid, places the people (the maddened crew as hostile zombied stalkers), dogs and lamps, adds the level to the graph and gives a ticket. \"Game\" goes back to viewing Cryostasis."},
}


class CryostasisPlugin(GamePlugin):
    id = "cryostasis"
    title = "Cryostasis / Анабиоз"
    card = "game.cryostasis"
    games = {"cryostasis": "Cryostasis: Sleep of Reason (AtmosFear)"}
    locales = LOCALES
    level_prefix = "cryo_"
    editor_keys = "cr"
    model_exts = (".cmf",)

    @staticmethod
    def _data(vfs):
        from . import game
        return game.data_dir(getattr(vfs, "source", "") or "") if vfs is not None else None

    def detect(self, vfs):
        return "cryostasis" if self._data(vfs) else None

    # ---- viewing
    LEVEL_RE = re.compile(r"[\\/]areas[\\/]([^\\/]+)[\\/](?:sectors[\\/][^\\/]+\.csf|[^\\/]+\.(?:map|prj|rsc))$", re.I)

    def level_of(self, node, vfs):
        """a level opens from any of its files: Areas/<lv>/<lv>.map (.prj, .rsc) or Sectors/*.csf"""
        if node.is_dir or not getattr(node, "disk", None) or not node.name.lower().endswith((".csf", ".map", ".prj", ".rsc")):
            return None
        m = self.LEVEL_RE.search(node.disk)
        data = self._data(vfs) if m else None
        if not data:
            return None
        return {"data": data, "level": m.group(1)}

    def resolver(self, data, vfs):
        from . import game as G
        g = G.game(data)
        pre = G.TEX_PREFIX.replace("\\", "/")
        root = os.path.normcase(os.path.abspath(getattr(vfs, "source", "") or ""))

        def strip(name):
            n_ = name.replace("\\", "/").lower()
            return n_[len(pre):] if n_.startswith(pre) else n_

        def get(name):
            return g.texture_dds(strip(name))

        def node_of(name, ext=None):
            f = g.texture_file(strip(name))
            if f is None or vfs is None:
                return None
            p = os.path.normcase(os.path.abspath(g.path(f[0])))
            if not p.startswith(root):
                return None
            return vfs.find(os.path.relpath(p, root).replace("\\", "/"))
        get.node = node_of
        get.prefetch = lambda names: None
        return get

    def load_level(self, handle, node, vfs, stage):
        from . import game as G, scene
        g = G.game(handle["data"])
        stage(0, 2, handle["level"])
        r, start = scene.view_level(g, handle["level"], lambda i, n: stage(1 + i / max(n, 1), 2, "objects"))
        if start is not None:
            r["start"] = start
        return r, self.resolver(handle["data"], vfs)

    def level_rows(self, r):
        rows = [("format", f"AtmosFear (Cryostasis): {r['cryo']}"),
                ("objects", f"{r['entities']} with models, {r['placed']} shown" +
                 (f", {len(r['missing'])} types without a model" if r["missing"] else "")),
                ("lamps", str(r["lamps"]))]
        return rows

    def load_model(self, node, data, vfs):
        if not node.name.lower().endswith(".cmf"):
            return None
        from . import atmos as A, game as G, scene
        d = self._data(vfs)
        g = G.game(d) if d else None
        f = A.read(data)
        parts = [p for p in A.meshes(f, g.shaders if g else {}) if not p["mat"]["hidden"]]
        if not parts:
            raise ValueError("no geometry")
        meshes = []
        for p in parts:
            p = G.xr_part(p)
            P = p["pos"]
            meshes.append({"pos": P, "nor": scene._normals(P.astype("float64"), p["idx"]).astype("float32"),
                           "uv": p["uv"], "idx": p["idx"].astype("uint32"), "texture": G.tex_name(p["mat"]["texture"]),
                           "shader": "def_shaders\\def_aref" if scene.kind_of(p["mat"], g) == "aref" else "default",
                           "material": p["mat"]["name"]})
        return {"format": "AtmosFear CMF (Cryostasis)", "type": "skinned" if f["bones"] else "static",
                "meshes": meshes, "bones": [b["name"] for b in f["bones"]], "motion_refs": [],
                "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}

    def model_resolver(self, node, vfs):
        d = self._data(vfs)
        return self.resolver(d, vfs) if d and node.name.lower().endswith(".cmf") else None

    def load_image(self, node, vfs):
        low = node.name.lower()
        if not low.endswith((".tga", ".bmp")) or not self._data(vfs):
            return None
        from . import images
        try:
            return images.dds(images.decode(node.read(), low[-4:]))
        except Exception:  # noqa: BLE001 - not an image we read
            return None

    # ---- transfer
    def level_name(self, handle):
        return re.sub(r"[^0-9a-z_]+", "_", (self.level_prefix + handle["level"]).lower())

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source):
        from . import game as G, scene
        return scene.to_sdk(G.game(handle["data"]), handle["level"], name, game_folder, target, progress, source=source)


PLUGIN = CryostasisPlugin()
