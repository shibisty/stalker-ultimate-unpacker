"""Metro 2033 / Metro 2033 Redux (4A Engine): content.vfi / .vfx archives with their patches, levels (level +
level.geom_pc + the baked light of level.lmap_pc + the objects of level.bin), models (.model / .mesh), textures in
pieces (.512 / .1024 / .2048 / .4096); a level into S.T.A.L.K.E.R. with its props, lamps, items, people,
monsters and campfires (scene.py)."""
import re

from ...core.plugin_api import GamePlugin

VIEW_TEXTURE = 1024        # textures in the viewer: up to 1024 (Redux keeps 4096 pieces, 16 MB each)
LOCALES = {
    "ru": {"game.metro": "4A Engine: content.vfi / .vfx — уровни, модели, текстуры; перенос уровней в S.T.A.L.K.E.R."},
    "uk": {"game.metro": "4A Engine: content.vfi / .vfx — рівні, моделі, текстури; перенесення рівнів у S.T.A.L.K.E.R."},
    "en": {"game.metro": "4A Engine: content.vfi / .vfx — levels, models, textures; levels into S.T.A.L.K.E.R."},
}


class MetroPlugin(GamePlugin):
    id = "metro"
    title = "Metro 2033 / Metro 2033 Redux"
    card = "game.metro"
    games = {"metro2033": "Metro 2033 (4A Engine)", "metro2033_redux": "Metro 2033 Redux (4A Engine)",
             "metro_ll": "Metro: Last Light (4A Engine)", "metro_ll_redux": "Metro: Last Light Redux (4A Engine)"}
    locales = LOCALES
    level_prefix = "metro_"
    editor_keys = "mx"

    # ---- files
    def mount(self, root):
        from . import foura
        ix = foura.index_of(root)
        if ix is None:
            return []
        arc = foura.FourAArchive(ix)
        arc.prefix = "content/"
        return [arc]

    def is_archive_name(self, name):
        return bool(re.search(r"(^|[\\/])content\.vf[ix]$", name, re.I))

    def open_archive(self, path):
        if not self.is_archive_name(path):
            return None
        from .foura import FourAArchive
        return FourAArchive(path)

    def detect(self, vfs):
        fa = next((a for a in vfs.archives if getattr(a, "kind", "") == "4a" and getattr(a, "game", None)), None)
        return fa.game if fa is not None else None

    @staticmethod
    def root_of(node, vfs):
        """".../content/" of a Metro file, or None"""
        game = (getattr(vfs, "game", None) or ("",))[0] if vfs is not None else ""
        low = node.path.lower()
        i = low.rfind("content/")
        if not str(game).startswith("metro") or i < 0:
            return None
        return node.path[:i + len("content/")]

    # ---- viewing
    def level_of(self, node, vfs):
        if node.name.lower() != "level" or node.parent is None:
            return None
        node.parent.ensure_listed()
        if "level.geom_pc" not in (node.parent.children or {}):
            return None
        root = self.root_of(node, vfs)
        return None if root is None else {"root": root, "level_dir": node.path[len(root):].rsplit("/", 1)[0]}

    def resolver(self, node, vfs, root):
        """Metro's textures: pieces as one DDS (aliases of Redux), the level's own lightmap (level.lmap_pc)"""
        from . import foura_level, foura_tex
        kids = (node.parent.children or {}) if node.parent is not None else {}
        cache = {}

        def read(rel):
            f = vfs.find(rel)
            return f.read() if f is not None and not f.is_dir else None

        def get(name):
            if name == foura_level.LMAP_NAME.lower():
                if "lm" not in cache:
                    lm = kids.get("level.lmap_pc")
                    cache["lm"] = foura_level.lightmap_dds(lm.read()) if lm is not None else None
                return cache["lm"]
            n_ = name.replace("\\", "/").lower()
            if "aliases" not in cache:
                cache["aliases"] = foura_tex.texture_aliases(read(root + "scripts/texture_aliases.bin"))
            for t_ in (n_, cache["aliases"].get(n_)):
                if not t_:
                    continue
                try:
                    d_ = foura_tex.texture_dds(read, root + "textures/" + t_, VIEW_TEXTURE)
                except ValueError:
                    d_ = None
                if d_ is not None:
                    return d_
            return None

        def node_of(name, ext=None):
            return vfs.find(root + "textures/" + name.replace("\\", "/").lower() + ".512")
        get.node = node_of
        get.prefetch = lambda names: None
        return get

    def load_level(self, handle, node, vfs, stage):
        from . import foura_level, foura_model, foura_objects
        root = handle["root"]
        kids = node.parent.children or {}
        stage(0, 3, "level")
        data = node.read()
        stage(1, 3, "level.geom_pc")
        geom = kids["level.geom_pc"].read()
        stage(2, 3, "geometry")
        r = foura_level.parse(data, geom)
        lb = kids.get("level.bin")
        r["metro_objects"] = None
        if lb is not None:                              # the level's objects: props, doors, wagons, people
            cache = {}

            def read(rel):
                f = vfs.find(root + "meshes/" + rel)
                return f.read() if f is not None and not f.is_dir else None

            def model_of(f):
                if f not in cache:
                    u = read(f + ".model")
                    try:
                        cache[f] = foura_model.read_model(u, read, f) if u else None
                    except Exception:  # noqa: BLE001 - an unreadable model is left out
                        cache[f] = None
                return cache[f]
            try:
                note, ents = foura_objects.entities(lb.read())
                pl = next((e for e in ents if e["cls"] == "PLAYER" and e.get("pose")), None)
                if pl is not None:                      # the camera starts where the player does
                    r["start"] = (pl["pose"][12:15], pl["pose"][8:11])
                placed = foura_objects.place(ents, model_of, foura_objects.attach_matrix)
                om, models, missing = foura_objects.object_meshes(placed, model_of)
                r["meshes"] += om
                r["metro_objects"] = {"note": note, "entities": len(ents), "placed": len(placed), "models": len(models),
                                      "missing": len(missing)}
            except Exception as e:  # noqa: BLE001 - the level is shown without its objects
                r["metro_objects"] = {"error": str(e)}
        return r, self.resolver(node, vfs, root)

    def level_rows(self, r):
        rows = [("format", f"4A (Metro), level v{r['version']}")]
        mo = r.get("metro_objects") or {}
        if mo.get("error"):
            rows.append(("level.bin", mo["error"]))
        elif mo:
            rows.append(("level.bin", f"{mo['entities']} objects ({mo['note']}), {mo['placed']} placed, "
                                      f"{mo['models']} models" + (f", {mo['missing']} not read" if mo["missing"] else "")))
        return rows

    def load_model(self, node, data, vfs):
        low = node.name.lower()
        root = self.root_of(node, vfs) if low.endswith((".model", ".mesh")) else None
        if root is None:
            return None
        from . import foura_model

        def read(rel):
            f = vfs.find(root + "meshes/" + rel)
            return f.read() if f is not None and not f.is_dir else None
        lp = node.path.lower()
        i = lp.rfind("meshes/")
        self_rel = node.path[i + 7:].rsplit(".", 1)[0] if i >= 0 else None
        if low.endswith(".mesh"):
            c9 = next((d for c, d in foura_model.chunk_list(data) if c == 9), None)
            d = {"parts": foura_model.parse_meshes(c9) if c9 is not None else [], "bones": None, "missing": [],
                 "skeleton_name": "", "mesh_names": [], "presets": []}
        else:
            d = foura_model.read_model(data, read, self_rel)
        meshes = foura_model.viewer_meshes(d["parts"])
        if not meshes:
            raise ValueError("no mesh" + (f" ({', '.join(d['missing'][:3])})" if d["missing"] else ""))
        typ = "skinned" if d.get("bones") and any("bones" in p for p in d["parts"]) else "static"
        return {"format": "4A model (Metro)", "type": typ, "meshes": meshes,
                "bones": [b["name"] for b in d.get("bones") or []], "motion_refs": [],
                "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes),
                "metro": d, "metro_root": root}

    def model_resolver(self, node, vfs):
        root = self.root_of(node, vfs)
        return self.resolver(node, vfs, root) if root else None

    def load_image(self, node, vfs):
        from . import foura_tex
        if not foura_tex.PIECE_RE.search(node.name) or node.parent is None:
            return None
        base = node.name.rsplit(".", 1)[0]
        node.parent.ensure_listed()
        kids = node.parent.children or {}

        def piece(rel):
            c = kids.get(rel.lower())
            return c.read() if c is not None and not c.is_dir else None
        return foura_tex.texture_dds(piece, base)

    # ---- into S.T.A.L.K.E.R.
    def level_name(self, handle):
        return re.sub(r"[^0-9a-z_]+", "_", (self.level_prefix + handle["level_dir"].rsplit("/", 1)[-1]).lower())

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source):
        from . import scene
        root, level_dir = handle["root"], handle["level_dir"]

        def read(rel):
            n = vfs.find(root + rel.replace("\\", "/"))
            return n.read() if n is not None and not n.is_dir else None

        def original(rel):
            n = vfs.find(root + rel.replace("\\", "/"))
            arc = getattr(n, "archive", None) if n is not None else None
            return arc.read_original(rel) if hasattr(arc, "read_original") else None
        return scene.to_sdk(read, level_dir, name, game_folder, target, progress, original, source=source)


PLUGIN = MetroPlugin()
