"""Unreal Engine 5 games from their IoStore containers: S.T.A.L.K.E.R. 2: Heart of Chornobyl. Opening the game folder
(or Stalker2/Content/Paks) mounts every .utoc with its .ucas as an archive of the file tree (Oodle Kraken blocks:
native_rs kraken.rs, Python twin in kraken_py.py); a package (.uasset) opens as a model (StaticMesh, SkeletalMesh with
the base colour textures of its materials) or as an image (Texture2D, virtual textures included). Class schema of
S.T.A.L.K.E.R. 2: stalker2.schema. A port of gmvjs @gmvjs/unreal5 (+ @gmvjs/codecs/oodle)."""
import os
import threading

from ...core.plugin_api import GamePlugin

LOCALES = {
    "ru": {"s2.title": 'Район S.T.A.L.K.E.R. 2 → X-Ray', "s2.info": 'Квадрат мира вокруг открытой ячейки (или вокруг камеры, если открыт весь мир) станет сценой SDK в <игра>/rawdata (текстуры — в её gamedata) и откроется в редакторе. Здания — статикой с лайтмапами, мелкие пропсы, деревья и кусты — MU-объектами, ландшафт — сеткой 2 м: карта цвета игры, по ней детальные текстуры слоёв грунта по маске (свой шейдер террейна), трава — детальными объектами, лампы ячеек — лампами сборки. При «В игру» наш xrLC посчитает свет, построит AI-сетку и добавит уровень в граф.', "s2.size": 'Размер района',
           "game.unreal5": "Unreal Engine 5: S.T.A.L.K.E.R. 2 — контейнеры IoStore (utoc/ucas, Oodle), модели StaticMesh и "
                           "SkeletalMesh с текстурами материалов, текстуры (и виртуальные)"},
    "uk": {"s2.title": 'Район S.T.A.L.K.E.R. 2 → X-Ray', "s2.info": "Квадрат світу навколо відкритої комірки (або навколо камери, якщо відкрито весь світ) стане сценою SDK у <гра>/rawdata (текстури — у її gamedata) і відкриється в редакторі. Будівлі — статикою з лайтмапами, дрібні пропси, дерева й кущі — MU-об'єктами, ландшафт — сіткою 2 м: карта кольору гри, по ній детальні текстури шарів ґрунту за маскою (свій шейдер террейну), трава — детальними об'єктами, лампи комірок — лампами збірки. При «У гру» наш xrLC порахує світло, побудує AI-сітку й додасть рівень у граф.", "s2.size": 'Розмір району',
           "game.unreal5": "Unreal Engine 5: S.T.A.L.K.E.R. 2 — контейнери IoStore (utoc/ucas, Oodle), моделі StaticMesh і "
                           "SkeletalMesh з текстурами матеріалів, текстури (і віртуальні)"},
    "en": {"s2.title": 'S.T.A.L.K.E.R. 2 region → X-Ray', "s2.info": 'A square of the world around the opened cell (or around the camera when the whole world is open) becomes an SDK scene in <game>/rawdata (textures in its gamedata) and opens in the editor. Buildings become static geometry with lightmaps; small props, trees and bushes MU objects; the landscape a 2 m grid: the game\'s colour map with the ground layers\' detail textures by a mask (a terrain shader of its own); grass becomes detail objects; the cells\' lamps light the build. "To the game" lights it with our xrLC, grows the AI grid and adds the level to the graph.', "s2.size": 'Region size',
           "game.unreal5": "Unreal Engine 5: S.T.A.L.K.E.R. 2 — IoStore containers (utoc/ucas, Oodle), StaticMesh and "
                           "SkeletalMesh models with their material textures, textures (virtual ones too)"},
}


def _archive(g, rd):
    """an IoStore container as the file tree's archive: its files from the directory index"""
    from ...core.archive import Archive, Entry

    class _A(Archive):
        kind = "unreal5"

        def __init__(self):
            super().__init__(rd.path)
            self.game, self.reader = g, rd
            for i, c in enumerate(rd.toc.chunks):
                if c.path:
                    self.entries.append(Entry(c.path, i, c.size, c.size, "iostore"))
            self.info = {"layout": f"IoStore v{rd.toc.version}", "files": len(self.entries),
                         "compression": ", ".join(m for m in rd.toc.methods if m != "None") or "—"}

        def read(self, e):
            return self.reader.read(e.offset)
    return _A()


class Unreal5Plugin(GamePlugin):
    id = "unreal5"
    title = "S.T.A.L.K.E.R. 2 (Unreal Engine 5)"
    card = "game.unreal5"
    games = {"stalker2": "S.T.A.L.K.E.R. 2: Heart of Chornobyl (Unreal Engine 5)"}
    locales = LOCALES
    model_exts = (".uasset",)
    level_prefix = "s2_"
    editor_keys = "s2"
    editor_options = ({"key": "s2_size", "label": "s2.size", "default": 256,
                       "choices": [(128, "128 × 128 м"), (256, "256 × 256 м"), (512, "512 × 512 м — тяжело"),
                                   (1024, "1024 × 1024 м — очень тяжело (десятки млн треугольников)")]},)

    def __init__(self):
        self._last = (None, None)
        self._lock = threading.Lock()

    @staticmethod
    def _paks(root):
        from . import game
        return game.paks_dir(root)

    def mount(self, root):
        paks = self._paks(root)
        if not paks:
            return []
        from . import game
        g = game.game(paks)
        out = []
        for rd in g.readers:
            if any(c.path for c in rd.toc.chunks):
                a = _archive(g, rd)
                a.prefix = ""
                out.append(a)
        return out

    def skip_files(self, root):
        paks = self._paks(root)
        if not paks:
            return set()
        return {os.path.join(paks, f) for f in os.listdir(paks) if f.lower().endswith((".utoc", ".ucas", ".pak"))}

    def detect(self, vfs):
        return "stalker2" if vfs is not None and self._paks(getattr(vfs, "source", "") or "") else None

    # ---- viewing
    def _asset(self, node):
        """the package of a tree node -> game.asset(...) result (cached for the last node), or None"""
        if not node.name.lower().endswith(".uasset") or getattr(node.archive, "kind", "") != "unreal5":
            return None
        key = (id(node.archive), node.entry.offset)
        with self._lock:
            if self._last[0] == key:
                return self._last[1]
        a = node.archive.game.asset(node.archive.reader, node.entry.offset)
        with self._lock:
            self._last = (key, a)
        return a

    def load_image(self, node, vfs):
        a = self._asset(node)
        return a[1] if a and a[0] == "texture" else None

    def load_model(self, node, data, vfs):
        a = self._asset(node)
        if a is None:
            return None
        if a[0] == "model":
            return a[1]
        if a[0] == "other":
            raise ValueError("в пакете нет StaticMesh, SkeletalMesh или Texture2D (классы: " + ", ".join(a[1]) + ")")
        return None

    def model_resolver(self, node, vfs):
        if getattr(node.archive, "kind", "") != "unreal5":
            return None
        return _resolver(node.archive.game)

    # ---- levels: World Partition cells, the streamed world
    def level_of(self, node, vfs):
        if node.is_dir or not node.name.lower().endswith(".umap") or getattr(node.archive, "kind", "") != "unreal5":
            return None
        return {"game": node.archive.game, "chunk": node.entry.offset, "reader": node.archive.reader}

    def load_level(self, handle, node, vfs, stage):
        from . import map as MP
        g = handle["game"]
        name = node.name
        stage(0, 3, name)
        pk, bulk = g.open_chunk(handle["reader"], handle["chunk"])
        pk.read_bulk = bulk
        classes = {g.class_name(e) for e in pk.exports}
        if "WorldPartitionRuntimeSpatialHash" in classes:
            from . import world as W
            return W.open_world(g, pk, stage), _resolver(g, MP_TEX)
        if not classes & {"World", "Level"}:
            raise ValueError("пакет не уровень")
        hlod = MP.grid_of(pk.name).lower().startswith("hlod")
        opts = {"terrain_for": None if hlod else (lambda box: g.terrain_cells(pk, box))}
        if not hlod:
            try:
                opts["area"] = g.area_cells(pk)
            except (ValueError, KeyError, IndexError):
                opts["area"] = None
        r = MP.load_map(g, pk, opts, lambda i, n, t: stage(min(1 + i / max(n, 1), 2.9), 3, t))
        r.update({"version": 0, "instances": [], "sun": None, "source": pk.name, "format": "UE5 World Partition",
                  "verts": sum(len(m["pos"]) for m in r["meshes"])})
        return r, _resolver(g, MP_TEX)

    # ---- transfer: a region of the world -> an SDK scene
    def level_name(self, handle):
        import re
        from .map import grid_of
        pk, _b = handle["game"].open_chunk(handle["reader"], handle["chunk"])
        stem = pk.name.rsplit("/", 1)[-1]
        g = grid_of(pk.name)
        if g:
            m = re.search(r"_X(-?\d+)Y(-?\d+)", stem)
            stem = f"x{m.group(1)}y{m.group(2)}" if m else stem
        return re.sub(r"[^0-9a-z_]+", "_", (self.level_prefix + stem).lower().replace("-", "m"))

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source, options=None):
        from . import transfer
        g = handle["game"]
        pk, bulk = g.open_chunk(handle["reader"], handle["chunk"])
        pk.read_bulk = bulk
        o = dict(options or {})
        o["size"] = int(o.pop("s2_size", 256) or 256)
        return transfer.to_sdk(g, pk, o, name, game_folder, target, progress, source)

    def level_rows(self, r):
        rows = [("format", r.get("format", ""))]
        for line in r.get("info") or []:
            k, _s, v = line.partition(": ")
            rows.append((k, v) if v else ("", k))
        return rows


MP_TEX = 512


def _resolver(g, size=None):
    """texture names: "package#hash" (a Texture2D), "ue5terrain@L_X_Y" (a piece of the terrain colour map)"""
    from .game import TEXTURE_SIZE

    def get(name):
        if name.startswith("ue5terrain@"):
            lv, tx, ty = (int(x) for x in name[11:].split("_"))
            try:
                return g.color_tile_dds(lv, tx, ty)
            except (ValueError, KeyError, IndexError):
                return None
        nm, _s, h = name.partition("#")
        return g.texture_dds(nm, int(h, 16) if h else None, size or TEXTURE_SIZE)
    get.node = lambda name, ext=None: None
    get.prefetch = lambda names: None
    return get


PLUGIN = Unreal5Plugin()
