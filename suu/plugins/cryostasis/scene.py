"""A Cryostasis level -> the viewer, and -> an SDK scene of S.T.A.L.K.E.R. (as the Survarium plugin writes one) that
our xrLC builds. Cryostasis lights its levels at run time (emitters, no baked light): the build lights them from the
level's own lamps (emlight_* emitters), which stay as R2 hanging lamps in the game.

* the sector geometry (Areas/<level>/Sectors/*.csf) is static, one object per geometry block (the game's
  "sector": a room, a corridor, a door frame); helper materials (NoMaterial, Hidden, volumes, portals) are left out;
* entities of entities.cfg / characters.cfg with a model are props (MU objects) in their bind pose; people become
  stalkers with their own look (zombied ones for the crew turned by the cold), dogs and the bear the game's monsters
  (people.py);
* surfaces: $transparent / ice / refract -> def_trans, decals and "_da" textures (diffuse + alpha) -> def_aref,
  water -> the game's water; the gamemtl from the material_* words of the shader;
* textures into gamedata/textures/cryostasis/... (TGA / BMP as uncompressed DDS);
* lamps: emlight_point* as points, emlight_projector* as spots (in the game too: R2 hanging lamps with flTypeSpot);
  the strongest directional emitter is the build's sun;
* the AI grid grows from the player spawn points and the people's places (on the floors); the first player spawn
  is the start."""
import json
import os
import re

import numpy as np

from ...core import sdk
from ...core.decompile import _pick_xrlc
from ...core.transfer import POINTS_FILE, material_of, placeholder_dds
from . import game as G

MU_DEFAULT = "def_shaders\\def_objects_lod"
WATER = ("effects\\water", "water\\water_water")


class CryoSceneError(ValueError):
    pass


ALPHA_TEST = 0.01            # a diffuse map with this share of see-through texels is alpha-tested


def kind_of(mat, g=None):
    """-> "water" | "trans" | "aref" | "solid"; g (game.Game): looks at the texture's alpha too - Cryostasis
    alpha-tests every diffuse map that has one, whatever its name"""
    fl, eff, tex = set(mat.get("flags") or ()), mat.get("effect", ""), mat.get("texture", "")
    if "$water" in fl or "water" in eff:
        return "water"
    if "$transparent" in fl or re.search(r"^(ice|refract|glass)", eff):
        return "trans"
    if "$decal" in fl or re.search(r"_da$", tex):
        return "aref"
    if g is not None and tex and g.alpha(tex) >= ALPHA_TEST:
        return "aref"
    return "solid"


def _words(mat):
    return " ".join([mat["name"], mat["texture"]] + [f[9:] for f in mat.get("flags") or () if f.startswith("material_")])


# ------------------------------------------------------------------------------------------------ viewer
def _normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def view_level(g, name, progress=None):
    """-> (r, start or None): the level for the viewer, merged by texture, no light (half the sky)"""
    lv = G.level(g, name)
    groups = {}

    def add(p, R=None, t=None):
        P = p["pos"].astype(np.float32)
        N = _normals(P.astype(np.float64), p["idx"]).astype(np.float32)
        if R is not None:
            P = (P @ R + t).astype(np.float32)
            N = N @ R
        k = kind_of(p["mat"], g)
        shader = {"trans": "def_shaders\\def_trans", "aref": "def_shaders\\def_aref"}.get(k, "default")
        key = (G.tex_name(p["mat"]["texture"]) or "cryostasis\\_none", shader)
        gr = groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0})
        gr["pos"].append(P)
        gr["nor"].append(N.astype(np.float32))
        gr["uv"].append(p["uv"])
        gr["idx"].append(p["idx"].astype(np.uint32) + gr["n"])
        gr["n"] += len(P)
    for p in lv["sectors"]:
        add(p)
    n = len(lv["entities"])
    shown = 0
    for i, e in enumerate(lv["entities"]):
        if progress and i % 20 == 0:
            progress(i, n)
        parts = g.model(e["model"])
        if not parts:
            continue
        shown += 1
        R, t = e["W"][:3, :3].astype(np.float32), e["W"][3, :3].astype(np.float32)
        for p in parts:
            add(p, R, t)
    meshes = []
    for (texture, shader), gr in groups.items():
        k = gr["n"]
        idx = np.concatenate(gr["idx"])
        light = np.zeros((k, 4), np.uint8)
        light[:, 3] = 160
        meshes.append({"pos": np.concatenate(gr["pos"]), "nor": np.concatenate(gr["nor"]), "uv": np.concatenate(gr["uv"]),
                       "uv2": np.zeros((k, 2), np.float32), "light": light, "sun": np.zeros(k, np.uint8), "lmap": "",
                       "idx": idx, "texture": texture, "shader": shader, "material": "",
                       "inst": np.full(len(idx), -1, np.int32)})
    start = (lv["players"][0], [0.0, 0.0, 1.0]) if lv["players"] else None
    r = {"version": 0, "meshes": meshes, "instances": [], "sun": None, "cryo": name,
         "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes),
         "entities": n, "placed": shown, "missing": lv["missing"], "lamps": len(lv["lamps"])}
    return r, start


# ------------------------------------------------------------------------------------------------ SDK scene
class _Textures:
    """the textures a scene uses, into gamedata/textures/cryostasis/...; a texture with a normal map gets an X-Ray
    bump pair (<name>_bump, <name>_bump#) and a line in textures.ltx [specification], as the game's own have"""
    def __init__(self, g, out_gamedata):
        self.g, self.out, self.uses, self.done, self.missing = g, out_gamedata, set(), {}, set()
        self.normals = {}
        self.bumps = 0

    def use(self, t, mat=None):
        if t:
            self.uses.add(t)
            if mat is not None and mat.get("normal") and t not in self.normals:
                self.normals[t] = (mat["normal"], mat.get("specular") or "")

    def _path(self, t, suffix=""):
        return os.path.join(self.out, "textures", "cryostasis", *t.split("/")) + suffix + ".dds"

    def write(self, game_read=None):
        from . import images
        for t in sorted(self.uses):
            data = self.g.texture_dds(t)
            self.done[t] = data is not None
            if data is None:
                self.missing.add(t)
                data = placeholder_dds()
            p = self._path(t)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
        lines = {}
        for t, (nrm, spec) in sorted(self.normals.items()):
            if not self.done.get(t):
                continue
            pb, px = self._path(t, "_bump"), self._path(t, "_bump#")
            if not (os.path.isfile(pb) and os.path.isfile(px)):       # textures shared by levels: made once
                n = self.g.image(nrm)
                if n is None:
                    continue
                try:
                    b, e = images.bump(n, self.g.image(spec) if spec else None)
                except (ValueError, IndexError):
                    continue
                with open(pb, "wb") as f:
                    f.write(b)
                with open(px, "wb") as f:
                    f.write(e)
            lines[G.tex_name(t)] = None
        self.bumps = len(lines)
        if lines and game_read is not None:
            text = (game_read("textures/textures.ltx") or b"").decode("cp1251", "replace")
            mats = re.findall(r"bump_mode\[use:[^\]]*\],\s*material\[([0-9.]+)\]", text)
            mat = max(set(mats), key=mats.count) if mats else "0.50"        # the game's usual one
            lines = {k: f"bump_mode[use:{k}_bump], material[{mat}]" for k in lines}
            new = spec_lines(text, lines)
            p = os.path.join(self.out, "textures", "textures.ltx")
            with open(p, "wb") as f:
                f.write(new.encode("cp1251", "replace"))


def spec_lines(text, lines):
    """textures.ltx with lines {texture: value} put into [specification] (earlier ones of ours replaced)"""
    out, in_spec, done = [], False, False
    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("["):
            if in_spec and not done:
                out += [f"\t{k:<40} = {v}" for k, v in lines.items()]
                done = True
            in_spec = st.lower() == "[specification]"
        elif in_spec and st.split("=", 1)[0].strip().lower() in {k.lower() for k in lines}:
            continue
        out.append(ln)
    if not done:
        if not in_spec:
            out.append("[specification]")
        out += [f"\t{k:<40} = {v}" for k, v in lines.items()]
    return "\r\n".join(out) + "\r\n"


def convert(g, level_name, name, out_raw, out_gamedata, game_read, progress=None, target="soc"):
    """g: game.Game; level_name: the folder under Data/Areas; name: the X-Ray level -> report"""
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    step(0, 5, "level")
    lv = G.level(g, level_name)
    if not lv["sectors"]:
        raise CryoSceneError(f"{level_name}: no geometry in its sectors")
    lib = sdk.read_xrlc_shaders(game_read("shaders_xrlc.xr") or b"")
    if not lib:
        raise CryoSceneError("the target game has no shaders_xrlc.xr")
    _gm = game_read("gamemtl.xr") or b""
    _gmf = sdk.read_gamemtl_flags(_gm)
    mtl_names = [n for i, n in sdk.read_gamemtl(_gm).items() if not _gmf.get(i, 0) & sdk.GM_DYNAMIC]
    tex = _Textures(g, out_gamedata)
    obj_dir = os.path.join(out_raw, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    report = {"static_objects": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0,
              "models_missing": list(lv["missing"])}

    def surface(mat, mu):
        k = kind_of(mat, g)
        gm = material_of(_words(mat), mtl_names)
        if k == "water":
            return {"shader": WATER[0], "texture": WATER[1], "xrlc": _pick_xrlc(lib, False, True, True),
                    "gamemtl": material_of("water", mtl_names), "two_sided": False}
        tex.use(mat["texture"], mat)
        t = G.tex_name(mat["texture"])
        if not t:
            return None
        if k == "trans":
            return {"shader": "def_shaders\\def_trans", "texture": t, "xrlc": _pick_xrlc(lib, True, True, True),
                    "gamemtl": gm, "two_sided": True}
        if k == "aref":                       # a prop's too: def_objects_lod would not alpha-test
            return {"shader": "def_shaders\\def_aref", "texture": t,
                    "xrlc": _pick_xrlc(lib, "$decal" not in mat["flags"] and "material_skiptrace" not in mat["flags"], mu, True),
                    "gamemtl": gm, "two_sided": True}
        if mu:
            return {"shader": MU_DEFAULT, "texture": t, "xrlc": _pick_xrlc(lib, True, True, True, MU_DEFAULT),
                    "gamemtl": gm, "two_sided": False}
        return {"shader": "default", "texture": t, "xrlc": _pick_xrlc(lib, True, False, True), "gamemtl": gm,
                "two_sided": False}

    def object_of(parts, mu):
        """parts -> .object bytes or None (one mesh)"""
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

    # ---- the sectors: one static object per geometry block
    step(1, 5, "sectors")
    scene, sector_items = [], []
    blocks = {}
    for p in lv["sectors"]:
        blocks.setdefault((p["file"], p["block"]), []).append(p)
    for k, ((fn, block), parts) in enumerate(blocks.items()):
        stem = re.sub(r"[^0-9A-Za-z_]+", "_", f"{fn.rsplit('.', 1)[0]}_{block}").strip("_")
        on = f"{name}_st_{k}_{stem}"[:60]
        data, tris = object_of(parts, False)
        if data is None:
            continue
        with open(os.path.join(obj_dir, on + ".object"), "wb") as f:
            f.write(data)
        scene.append((on, ref_prefix + on, np.eye(4)))
        sector_items.append((on, "sector_0"))
        report["static_objects"] += 1
        report["static_tris"] += tris

    # ---- the props; people and creatures
    step(2, 5, "props")
    from . import atmos as A_, people as P_
    written, kinds = {}, {}
    people, pickups = [], []
    for i, e in enumerate(lv["entities"]):
        m = e["model"]
        if m not in kinds:
            u = g.read("models/" + m)
            try:
                kinds[m] = P_.kind_of(m, A_.read(u) if u else None)
            except (ValueError, IndexError, KeyError):
                kinds[m] = ("prop", "")
        kind, comm = kinds[m]
        if kind == "skip":
            continue
        if kind == "person":
            people.append((i, [float(x) for x in e["W"][3, :3]], P_.yaw_of(e["W"]), m, "", comm))
            continue
        if kind.startswith("monster:"):
            pickups.append((kind, i, [float(x) for x in e["W"][3, :3]], m, ""))
            continue
        if m not in written:
            parts = g.model(m)
            stem = re.sub(r"[^0-9A-Za-z_]+", "_", m.rsplit(".", 1)[0]).strip("_")
            on = f"{name}_mu_{stem}"[:60]
            data, _t = object_of(parts, True) if parts else (None, 0)
            if data is None:
                written[m] = None
                report["models_missing"].append(m)
                continue
            with open(os.path.join(obj_dir, "mu", on + ".object"), "wb") as f:
                f.write(data)
            written[m] = on
            report["mu_models"] += 1
        if written[m] is None:
            continue
        scene.append((f"{written[m]}_{i}", ref_prefix + "mu\\" + written[m], e["W"]))
        report["mu_placed"] += 1
    people_visuals = {}
    if people:
        from ...core.transfer import human_ogf
        tpl = human_ogf.find_template(game_read)
        if tpl is None:
            report["people_note"] = "no stalker model in the target game to copy"
        else:
            vis = P_.write_models(g, {p[3] for p in people}, tpl, tex, out_gamedata)
            people_visuals = {k: v for k, v in vis.items() if v}
            report["people_models"] = len(people_visuals)
            report["people_failed"] = sorted(k for k, v in vis.items() if not v)
    report["people"] = len(people)
    report["monsters"] = len(pickups)

    # ---- the scene parts
    step(3, 5, "scene")
    from ...core import decompile_parts as dp
    from ...core.xform import decompose
    gid = sdk.guid()
    lvl_dir = os.path.join(out_raw, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    lvl = sdk.level_ltx(name, gid)
    lvl.w("build_params", "xrlc", "soc" if target == "soc" else "cs")
    if lv.get("sun"):                         # the open decks: the level's strongest directional emitter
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
    from ...core.transfer.lamps import angles_of
    for k, lp in enumerate(lamps):
        spot = lp.get("dir") is not None
        dp.light_object(Lt, f"object_{k}", re.sub(r"[^0-9A-Za-z_]+", "_", lp["name"]) or "light", lp["pos"],
                        angles_of(lp["dir"]) if spot else (0.0, 0.0, 0.0), dp.D3D_SPOT if spot else dp.D3D_POINT,
                        lp["color"], lp["brightness"], lp["range"], (1.0, 0.0, 0.0), lp.get("cone", 0.0) if spot else 0.0,
                        0, dp.FL_AFFECT_STATIC | dp.FL_AFFECT_DYNAMIC)
    Lt.w("main", "objects_count", len(lamps))
    Lt.w("main", "version", 0)
    Lt.w("main", "flags", 0)
    # particles: snow and haze as the target game's own systems (level.ps_static), fires as its campfires
    lib_names = set()
    plib = game_read("particles.xr") or b""
    for k_ in {k for e in lv["effects"] for k in e["kinds"]}:
        if k_.encode("cp1251") + b"\0" in plib:
            lib_names.add(k_)
    Ps = sdk.part_ltx(gid)
    nps, fires = 0, []
    for e in lv["effects"]:
        if e["kinds"][0] == "fire":
            fires.append([float(x) for x in e["pos"]])
            continue
        ref = next((k_ for k_ in e["kinds"] if k_ in lib_names), None)
        if ref is None:
            continue
        dp.particle_object(Ps, f"object_{nps}", f"{e['gfx']}_{nps}", ref, [float(x) for x in e["pos"]])
        nps += 1
    Ps.w("main", "objects_count", nps)
    Ps.w("main", "version", 0)
    Ps.w("main", "flags", 0)
    report["particles"] = nps
    report["fires"] = len(fires)
    parts_out = [("scene_object.part", part), ("sector.part", S), ("light.part", Lt)]
    psp = os.path.join(lvl_dir, "ps.part")
    if nps:
        parts_out.append(("ps.part", Ps))
    elif os.path.isfile(psp):
        os.remove(psp)
    for fn, L in parts_out:
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(L.bytes())
    seeds = lv["players"] + [p[1] for p in people] + [p[2] for p in pickups]
    report.update(lamps=len(lamps), seeds=seeds, start=seeds[0] if seeds else None,
                  lamp_points=[{k_: lp[k_] for k_ in ("pos", "color", "brightness", "range", "anim", "dir", "cone")
                                if k_ in lp} for lp in lamps])
    with open(os.path.join(lvl_dir, POINTS_FILE), "w") as f:
        json.dump({"start": report["start"], "seeds": seeds, "lamps": report["lamp_points"],
                   "people": people if people_visuals else [], "people_visuals": people_visuals,
                   "pickups": pickups, "pickup_visuals": {}, "fires": fires}, f)
    step(4, 5, "textures")
    tex.write(game_read)
    report.update(scene_objects=len(scene), textures=sum(tex.done.values()), bumps=tex.bumps, textures_missing=sorted(tex.missing)[:20],
                  models_missing=sorted(set(report["models_missing"]))[:20])
    step(5, 5, "done")
    return report


def to_sdk(g, level_name, name, game_folder, target=None, progress=None, source=None):
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(g, level_name, name, out_raw, out_gamedata, game_read, prog, tgt)
    return transfer.to_sdk(name, game_folder, conv, target, progress, indoor=True, source=source)


def to_game(g, level_name, name, game_folder, target=None, release=False, progress=None):
    from ...core import transfer

    def conv(out_raw, out_gamedata, game_read, prog, tgt):
        return convert(g, level_name, name, out_raw, out_gamedata, game_read, prog, tgt)
    return transfer.to_game(name, game_folder, conv, target, release, progress, indoor=True)
