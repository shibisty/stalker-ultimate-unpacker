"""Survarium (Vostok Engine): resources.NN.db archives as one tree, maps (projects/<map>/<mode>/client_project)
shown whole, a map into S.T.A.L.K.E.R. with its terrain, buildings, props, foliage, grass, water and lamps
(scene.py; the light is built anew by our xrLC - Survarium bakes none)."""
import os
import re

from ...core.plugin_api import GamePlugin

LOCALES = {
    "ru": {"game.survarium": "Vostok: resources.NN.db — карты, текстуры; перенос карт в S.T.A.L.K.E.R. (геометрия, пропсы, свет, трава, вода)",
           "sv.title": "Карта Survarium → X-Ray",
           "sv.info": "Карта станет сценой SDK в <игра>/rawdata (текстуры — в её gamedata) и откроется в редакторе. Свет в Survarium не запечён: при «В игру» наш xrLC посчитает солнце, небо и лампы карты, построит AI-сетку, добавит уровень в граф и выдаст билет. «Игра» вернёт к просмотру Survarium."},
    "uk": {"game.survarium": "Vostok: resources.NN.db — карти, текстури; перенесення карт у S.T.A.L.K.E.R. (геометрія, пропси, світло, трава, вода)",
           "sv.title": "Карта Survarium → X-Ray",
           "sv.info": "Карта стане сценою SDK у <гра>/rawdata (текстури — у її gamedata) і відкриється в редакторі. Світло в Survarium не запечене: під час «У гру» наш xrLC порахує сонце, небо й лампи карти, побудує AI-сітку, додасть рівень у граф і видасть квиток. «Гра» поверне до перегляду Survarium."},
    "en": {"game.survarium": "Vostok: resources.NN.db — maps, textures; maps into S.T.A.L.K.E.R. (geometry, props, light, grass, water)",
           "sv.title": "Survarium map → X-Ray",
           "sv.info": "The map becomes an SDK scene in <game>/rawdata (textures into its gamedata) and opens in the editor. Survarium bakes no light: \"To the game\" has our xrLC compute the sun, the sky and the map's lamps, makes the AI grid, adds the level to the graph and gives a ticket. \"Game\" goes back to viewing Survarium."},
}


class SurvariumPlugin(GamePlugin):
    id = "survarium"
    title = "Survarium"
    card = "game.survarium"
    games = {"survarium": "Survarium (Vostok Engine)"}
    locales = LOCALES
    level_prefix = "surv_"
    editor_keys = "sv"

    def mount(self, root):
        from . import vostok
        vdir = vostok.vostok_folder(root)
        if vdir is None:
            return []
        arc = vostok.vfs_archive(vdir)
        rel = os.path.relpath(vdir, root).replace("\\", "/")
        arc.prefix = "" if rel in (".", "") else rel.rstrip("/") + "/"
        return [arc]

    def skip_files(self, root):
        from . import vostok
        vdir = vostok.vostok_folder(root)
        if vdir is None:
            return set()
        return {os.path.join(vdir, f) for f in os.listdir(vdir) if vostok.DB_RE.match(f)}

    def detect(self, vfs):
        return "survarium" if any(getattr(a, "kind", "") == "vostok" for a in vfs.archives) else None

    def level_of(self, node, vfs):
        arc = getattr(node, "archive", None)
        if getattr(arc, "kind", "") != "vostok" or node.name.lower() != "client_project":
            return None
        rel = node.path[len(arc.prefix):] if node.path.startswith(arc.prefix) else node.path
        m = re.match(r"^(projects/[^/]+/[^/]+)/client_project$", rel.lower())
        return {"arc": arc.vostok, "project": m.group(1), "prefix": arc.prefix} if m else None

    def load_level(self, handle, node, vfs, stage):
        from . import scene
        arc, project, root = handle["arc"], handle["project"], handle["prefix"]
        stage(0, 2, project)
        r, _start = scene.view_level(arc, project, lambda i, n: stage(i / max(n, 1), 2, "geometry"))
        pre = scene.TEX_PREFIX.replace("\\", "/")

        def node_of(name, ext=None):
            n_ = name.replace("\\", "/").lower()
            if n_.startswith(pre):
                n_ = n_[len(pre):]
            return vfs.find(root + "textures/" + n_ + ".dds")

        def get(name):
            f = node_of(name)
            return f.read() if f is not None and not f.is_dir else None
        get.node = node_of
        get.prefetch = lambda names: None
        return r, get                      # no start: an outdoor map is seen from outside

    def level_rows(self, r):
        rows = [("format", f"Survarium (Vostok): {r['vostok']}"),
                ("models", f"{r['models']}" + (f", {len(r['missing'])} not read" if r["missing"] else ""))]
        return rows

    def level_name(self, handle):
        stem = "_".join(handle["project"].split("/")[1:3])
        return re.sub(r"[^0-9a-z_]+", "_", (self.level_prefix + stem).lower())

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source):
        from . import scene
        return scene.to_sdk(handle["arc"], handle["project"], name, game_folder, target, progress, source=source)


PLUGIN = SurvariumPlugin()
