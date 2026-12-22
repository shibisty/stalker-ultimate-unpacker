"""A Source 1 map (CS:GO) -> the viewer, and -> an SDK scene of S.T.A.L.K.E.R. that our xrLC builds:

* brush faces and displacements are static, one object per material; a displacement blending two textures
  (WorldVertexTransition) is cut by its vertex alpha into steps, each with both textures mixed at its share
  (game.wvt_split); tool, sky, trigger and nodraw faces and the 3D-sky area are left out (the sky is the target
  game's own);
* static props and prop entities with a model are props (MU objects), one model per mdl and skin;
* surfaces: $alphatest -> def_aref, $translucent / $additive -> def_trans, water -> the game's water; a $bumpmap
  becomes an X-Ray bump (core.transfer.textures); the gamemtl from the material's words;
* light: the map's world lights (vrad's: point, spot, surface) as lamps, the sky light as the build's sun;
  an outdoor level (the target game's own weather);
* the AI grid grows from the spawn points (CT first; the first one is the start)."""
import json
import os
import re

import numpy as np

from ...core import sdk
from ...core.decompile import _pick_xrlc
from ...core.transfer import POINTS_FILE, material_of
from . import game as G

MU_DEFAULT = "def_shaders\\def_objects_lod"
WATER = ("effects\\water", "water\\water_water")


class SourceSceneError(ValueError):
    pass


def kind_of(mat):
    if mat.get("water"):
        return "water"
    if mat.get("trans"):
        return "trans"
    if mat.get("alpha"):
        return "aref"
    return "solid"


def _normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ viewer
def view_level(g, name, progress=None):
    lv = g.level(name, progress)
    groups = {}

    def add(p, R=None, t=None):
        P = p["pos"].astype(np.float32)
        N = p["nor"].astype(np.float32)
        if R is not None:
            P = (P @ R + t).astype(np.float32)
            N = N @ R
        k = kind_of(p["mat"])
        shader = {"trans": "def_shaders\\def_trans", "aref": "def_shaders\\def_aref"}.get(k, "default")
        key = (g.tex_name(p["mat"]["texture"]) or g.folder + "\\_none", shader)
        gr = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0})
        gr["pos"].append(P)
        gr["nor"].append(N.astype(np.float32))
        gr["uv"].append(p["uv"].astype(np.float32))
        gr["idx"].append(p["idx"].astype(np.uint32) + gr["n"])
        gr["n"] += len(P)
    for p in lv["sectors"]:
        add(p)
    n = len(lv["props"])
    shown = 0
    for i, e in enumerate(lv["props"]):
        if progress and i % 50 == 0:
            progress(i, n)
        parts = g.model(e["model"], e["skin"])
        if not parts:
            continue
        shown += 1
        R, t = e["W"][:3, :3].astype(np.float32), e["W"][3, :3].astype(np.float32)
        for p in parts:
            add(p, R, t)
    meshes = []
    for (texture, shader), gr in groups.items():
        k = gr["n"]
        idx = np.concatenate(gr["idx"]).reshape(-1, 3)
        light = np.zeros((k, 4), np.uint8)
        light[:, 3] = 200
        meshes.append({"pos": np.concatenate(gr["pos"]), "nor": np.concatenate(gr["nor"]), "uv": np.concatenate(gr["uv"]),
                       "uv2": np.zeros((k, 2), np.float32), "light": light, "sun": np.zeros(k, np.uint8), "lmap": "",
                       "idx": idx, "texture": texture, "shader": shader, "material": "",
                       "inst": np.full(len(idx), -1, np.int32)})
    start = (lv["players"][0], [0.0, 0.0, 1.0]) if lv["players"] else None
    r = {"version": 0, "meshes": meshes, "instances": [], "sun": None, "source": name, "format": lv["format"],
         "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes),
         "props": n, "placed": shown, "lamps": len(lv["lamps"]), "disp": lv.get("disp", 0)}
    return r, start


# ------------------------------------------------------------------ SDK scene
def _sink(g, out_gamedata):
    from ...core.transfer.textures import TextureSink
    return TextureSink(out_gamedata, g.folder, g.texture_dds, g.image, g.tex_name, reuse=lambda t: t in g.blends or t in getattr(g, "derived", {}))


def convert(g, map_name, name, out_raw, out_gamedata, game_read, progress=None, target="soc"):
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    step(0, 5, "map")
    lv = g.level(map_name)
    if not lv["sectors"]:
        raise SourceSceneError(f"{map_name}: no geometry")
    lib = sdk.read_xrlc_shaders(game_read("shaders_xrlc.xr") or b"")
    if not lib:
        raise SourceSceneError("the target game has no shaders_xrlc.xr")
    _gm = game_read("gamemtl.xr") or b""
    _gmf = sdk.read_gamemtl_flags(_gm)
    mtl_names = [n for i, n in sdk.read_gamemtl(_gm).items() if not _gmf.get(i, 0) & sdk.GM_DYNAMIC]
    tex = _sink(g, out_gamedata)
    obj_dir = os.path.join(out_raw, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    report = {"static_objects": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0, "models_missing": []}

    def surface(mat, mu):
        k = kind_of(mat)
        gm = material_of(f"{mat['name']} {mat['texture']}", mtl_names)
        if k == "water":
            return {"shader": WATER[0], "texture": WATER[1], "xrlc": _pick_xrlc(lib, False, True, True),
                    "gamemtl": material_of("water", mtl_names), "two_sided": False}
        if not mat["texture"]:
            return None
        tex.use(mat["texture"], {"normal": ("#n:" + mat["normal"]) if mat["normal"] else ""})
        t = g.tex_name(mat["texture"])
        if k == "trans":
            return {"shader": "def_shaders\\def_trans", "texture": t, "xrlc": _pick_xrlc(lib, True, True, True),
                    "gamemtl": gm, "two_sided": True}
        if k == "aref":
            return {"shader": "def_shaders\\def_aref", "texture": t, "xrlc": _pick_xrlc(lib, True, mu, True),
                    "gamemtl": gm, "two_sided": True}
        if mu:
            return {"shader": MU_DEFAULT, "texture": t, "xrlc": _pick_xrlc(lib, True, True, True, MU_DEFAULT),
                    "gamemtl": gm, "two_sided": False}
        return {"shader": "default", "texture": t, "xrlc": _pick_xrlc(lib, True, False, True), "gamemtl": gm,
                "two_sided": False}

    def object_of(parts, mu):
        surfs, sidx, P, UV, F, S, base = [], {}, [], [], [], [], 0
        for p in parts:
            s = surface(p["mat"], mu)
            if s is None or not len(p["idx"]):
                continue
            key = (s["shader"], s["texture"], s["gamemtl"], s["xrlc"], s["two_sided"])
            if key not in sidx:
                sidx[key] = len(surfs)
                surfs.append(dict(s, name=f"{s['texture'].rsplit(chr(92), 1)[-1] or 'surface'}_{len(surfs)}"))
            P.append(p["pos"])
            UV.append(p["uv"])
            F.append(p["idx"].astype(np.int64) + base)
            S.append(np.full(len(p["idx"]), sidx[key]))
            base += len(p["pos"])
        if not P:
            return None, 0
        mesh = {"name": "sector_0" if not mu else "mesh_0", "pos": np.concatenate(P), "nor": None,
                "uv": np.concatenate(UV), "faces": np.concatenate(F), "surface": np.concatenate(S)}
        return sdk.write_object([mesh], surfs, flags=sdk.EO_MULTIPLE_USAGE if mu else 0), int(sum(len(f) for f in F))

    step(1, 5, "brushes")
    scene, sector_items = [], []
    for k, p in enumerate(lv["sectors"]):
        stem = re.sub(r"[^0-9A-Za-z_]+", "_", p["mat"]["name"].rsplit("/", 1)[-1]).strip("_")
        on = f"{name}_st_{k}_{stem}"[:60]
        data, tris = object_of([p], False)
        if data is None:
            continue
        with open(os.path.join(obj_dir, on + ".object"), "wb") as f:
            f.write(data)
        scene.append((on, ref_prefix + on, np.eye(4)))
        sector_items.append((on, "sector_0"))
        report["static_objects"] += 1
        report["static_tris"] += tris

    step(2, 5, "props")
    written = {}
    for i, e in enumerate(lv["props"]):
        key = (e["model"], e["skin"])
        if key not in written:
            parts = g.model(e["model"], e["skin"])
            stem = re.sub(r"[^0-9A-Za-z_]+", "_", re.sub(r"^models/|\.mdl$", "", e["model"])).strip("_")
            on = f"{name}_mu_{stem}{'_s' + str(e['skin']) if e['skin'] else ''}"[:60]
            data, _t = object_of(parts, True) if parts else (None, 0)
            if data is None:
                written[key] = None
                report["models_missing"].append(e["model"])
                continue
            with open(os.path.join(obj_dir, "mu", on + ".object"), "wb") as f:
                f.write(data)
            written[key] = on
            report["mu_models"] += 1
        if written[key] is None:
            continue
        scene.append((f"{written[key]}_{i}", ref_prefix + "mu\\" + written[key], e["W"]))
        report["mu_placed"] += 1

    step(3, 5, "scene")
    from ...core import decompile_parts as dp
    from ...core.transfer.lamps import angles_of
    from ...core.xform import decompose
    gid = sdk.guid()
    lvl_dir = os.path.join(out_raw, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    lvl = sdk.level_ltx(name, gid)
    lvl.w("build_params", "xrlc", "soc" if target == "soc" else "cs")
    if lv.get("sun"):
        lvl.w("build_params", "sun_dir", ",".join(f"{x:.4f}" for x in lv["sun"][0]))
    with open(os.path.join(out_raw, "levels", name + ".level"), "wb") as f:
        f.write(lvl.bytes())
    part = sdk.part_ltx(gid)
    for k, (oname, ref, M) in enumerate(scene):
        pos, hpb, scale = decompose(M)
        s_ = f"object_{k}"
        part.w(s_, "clsid", 2)
        part.w(s_, "co_flags", 0)
        part.w(s_, "name", oname)
        part.w(s_, "position", sdk.fvec(pos))
        part.w(s_, "rotation", sdk.fvec((hpb[1], hpb[0], hpb[2])))
        part.w(s_, "scale", sdk.fvec(scale))
        part.w(s_, "version", 0x12)
        part.w(s_, "reference_name", ref)
        part.w(s_, "flags", 0)
    part.w("main", "objects_count", len(scene))
    part.w("main", "version", 0)
    part.w("main", "flags", 0)
    S = sdk.part_ltx(gid)
    dp._custom(S, "object_0", dp.CLS_SECTOR, "sector_0")
    S.w("object_0", "version", 0x12)
    S.w("object_0", "sector_color", "120,160,200,255")
    S.w("object_0", "default", "off")
    S.w("object_0", "items_count", len(sector_items))
    for k, (obj, mesh) in enumerate(sector_items):
        S.w("object_0", f"item_object_name_{k:04d}", obj)
        S.w("object_0", f"item_mesh_name_{k:04d}", mesh)
    S.w("object_0", "change_map_to_idx", 255)
    S.w("main", "objects_count", 1)
    S.w("main", "version", 0)
    S.w("main", "flags", 0)
    lamps = lv["lamps"]
    Lt = sdk.part_ltx(gid)
    for k, lp in enumerate(lamps):
        spot = lp.get("dir") is not None
        dp.light_object(Lt, f"object_{k}", f"light_{k}", lp["pos"],
                        angles_of(lp["dir"]) if spot else (0.0, 0.0, 0.0), dp.D3D_SPOT if spot else dp.D3D_POINT,
                        lp["color"], lp["brightness"], lp["range"], (1.0, 0.0, 0.0), lp.get("cone", 0.0) if spot else 0.0,
                        0, dp.FL_AFFECT_STATIC | dp.FL_AFFECT_DYNAMIC)
    Lt.w("main", "objects_count", len(lamps))
    Lt.w("main", "version", 0)
    Lt.w("main", "flags", 0)
    for fn, L in (("scene_object.part", part), ("sector.part", S), ("light.part", Lt)):
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(L.bytes())
    seeds = lv["players"]
    report.update(lamps=len(lamps), seeds=seeds, start=seeds[0] if seeds else None,
                  lamp_points=[{k_: lp[k_] for k_ in ("pos", "color", "brightness", "range", "anim", "dir", "cone")
                                if k_ in lp} for lp in lamps])
    with open(os.path.join(lvl_dir, POINTS_FILE), "w") as f:
        json.dump({"start": report["start"], "seeds": seeds, "lamps": report["lamp_points"]}, f)
    step(4, 5, "textures")
    tex.write(game_read)
    report.update(scene_objects=len(scene), textures=sum(tex.done.values()), bumps=tex.bumps,
                  textures_missing=sorted(tex.missing)[:20], models_missing=sorted(set(report["models_missing"]))[:20])
    step(5, 5, "done")
    return report


def to_sdk(g, map_name, name, game_folder, target=None, progress=None, source=None):
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(g, map_name, name, out_raw, out_gamedata, game_read, prog, tgt)
    return transfer.to_sdk(name, game_folder, conv, target, progress, indoor=False, source=source)
