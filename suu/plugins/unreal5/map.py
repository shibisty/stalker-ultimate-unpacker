"""Levels of UE5 games (.umap; S.T.A.L.K.E.R. 2: World Partition cells). Static mesh components are placed by their
transform chain (RelativeLocation / RelativeRotation / RelativeScale3D up the AttachParent links, archetypes of
Blueprint components merged under them); instanced static mesh components add their per-instance transforms; spline
meshes are bent; baked foliage actors give trees and bushes; landscape components are meshed from their heightmaps
and coloured by the terrain colour map. Everything is gathered by texture into the viewer's meshes (X-Ray axes).
The placements are kept too (r["placements"]): the transfer to X-Ray starts from them. A port of gmvjs
@gmvjs/unreal5 map.ts."""
import re
import struct

import numpy as np

from . import foliage as F, landscape as L, spline as S
from .game import COLOR_TILE, TERRAIN_QUADS, xr
from .props import Ref
from .xform import IDENTITY, local_of, normalized_rows, transform

MESH_CLASS = re.compile(r"StaticMeshComponent$")
FOLIAGE_LOD = {"TreeBakedFoliage": 3, "BushBakedFoliage": 3, "GrassBakedFoliage": 9}
FOLIAGE_TRIS, TOTAL_TRIS = 6_000_000, 10_000_000
LAND_SHADER = "terrain"
LIGHT_CLASSES = ("PointLightComponent", "SpotLightComponent", "RectLightComponent")


def grid_of(name):
    """grid of a World Partition cell package: <Grid>_L0_X<i>Y<j>"""
    m = re.search(r"([^/]+?)_L\d+_X-?\d+Y-?\d+(?:_DL\w+)?$", name)
    return m.group(1) if m else ""


# ------------------------------------------------------------------ transforms of components
def component_world(g, pk):
    """components of a level package and their world matrices (AttachParent chains, memoized)"""
    comps = g.components(pk)
    by = {c["index"]: c for c in comps}
    memo = {}

    def world(i, depth=0):
        if i in memo:
            return memo[i]
        c = by.get(i)
        if c is None or "error" in c or depth > 64:
            return IDENTITY
        p = c["props"]
        local = local_of(p)
        # an AttachParent inherited from an archetype points into the Blueprint package, not this level
        parent = None if "AttachParent" in c["frm"] else p.get("AttachParent")
        m = local
        if isinstance(parent, Ref) and parent.ref > 0:
            P = world(parent.ref - 1, depth + 1)
            abs_r, abs_s = p.get("bAbsoluteRotation") is True, p.get("bAbsoluteScale") is True
            # the flags may come from class defaults (not saved): a child at its parent's world position far from
            # the origin is placed absolutely (baked cable meshes of S.T.A.L.K.E.R. 2)
            same = np.linalg.norm(local[3, :3] - P[3, :3]) < 1 and np.linalg.norm(P[3, :3]) > 1000
            abs_l = p.get("bAbsoluteLocation") is True or same
            if not (abs_l and abs_r and abs_s):
                if abs_r or abs_s:
                    Q = np.eye(4)
                    Q[:3, :3] = normalized_rows(P, abs_r, abs_s)
                    Q[3, :3] = P[3, :3]
                else:
                    Q = P
                m = local @ Q
                if abs_l:
                    m[3, :3] = local[3, :3]
        memo[i] = m
        return m
    return comps, world


def light_components(g, pk, cls_rx):
    """exports of some classes with their transforms, without archetypes (cheap) -> [(index, name, props, M)]"""
    memo = {}

    def world(i, depth=0):
        if i in memo:
            return memo[i]
        p = g.export_props(pk, i) if depth <= 32 else None
        if not p:
            return IDENTITY
        local = local_of(p)
        par = p.get("AttachParent")
        m = local @ world(par.ref - 1, depth + 1) if isinstance(par, Ref) and par.ref > 0 else local
        memo[i] = m
        return m
    rx = re.compile(cls_rx)
    out = []
    for i, e in enumerate(pk.exports):
        if not rx.search(g.class_name(e) or ""):
            continue
        p = g.export_props(pk, i)
        if p:
            out.append((i, e.name, p, world(i)))
    return out


def packed_instances(r, num_custom):
    """per-instance transforms of an instanced static mesh component as S.T.A.L.K.E.R. 2 stores them after the
    properties: u8 3, i32 element size 40, i32 count; each instance is a 3×4 rotation/scale matrix in half floats
    (rows X, Y, Z with a padding column) and the translation as three floats + 1.0; then the custom data floats
    (i32 4, i32 count × NumCustomDataFloats). -> (k, 4, 4) or None"""
    u, end = r.u, r.end
    for p in range(r.p, min(end - 9, r.p + 1024) + 1):
        if u[p] != 3:
            continue
        es, n = struct.unpack_from("<ii", u, p + 1)
        if es != 40:
            continue
        at = p + 9
        after = at + 40 * n
        if n < 0 or after > end:
            continue
        if num_custom > 0 and (after + 8 > end or struct.unpack_from("<ii", u, after) != (4, n * num_custom)):
            continue
        a = np.frombuffer(u, np.uint8, 40 * n, at).reshape(n, 40)
        h = a[:, :24].copy().view("<f2").astype(np.float64)        # (n, 12)
        f = a[:, 24:36].copy().view("<f4").astype(np.float64)      # (n, 3)
        M = np.zeros((n, 4, 4))
        M[:, 0, :3], M[:, 1, :3], M[:, 2, :3] = h[:, 0:3], h[:, 4:7], h[:, 8:11]
        M[:, 3, :3], M[:, 3, 3] = f, 1
        return M
    return None


# ------------------------------------------------------------------ gathering geometry by texture
class Builder:
    """placed parts (UE axes, cm) gathered by texture and shader into viewer meshes (X-Ray axes, m)"""

    def __init__(self):
        self.groups = {}
        self.tris = 0

    def add(self, parts, Ms, layer=""):
        Ms = np.asarray(Ms, np.float64).reshape(-1, 4, 4)
        if not len(Ms):
            return
        R = Ms[:, :3, :3]
        t = Ms[:, 3, :3]
        det = np.linalg.det(R)
        RN = np.linalg.inv(np.where(np.abs(det)[:, None, None] > 1e-12, R, np.eye(3))).transpose(0, 2, 1)
        for p in parts:
            if p.get("hidden"):
                continue
            P0 = np.asarray(p["pos"], np.float64)
            N0 = np.asarray(p["nor"], np.float64)
            idx = np.asarray(p["idx"], np.int64).reshape(-1, 3)
            if not len(P0) or not len(idx):
                continue
            k, n = len(Ms), len(P0)
            P = np.einsum("nj,kji->kni", P0, R) + t[:, None, :]
            N = np.einsum("nj,kji->kni", N0, RN)
            I = idx[None, :, :] + (np.arange(k) * n)[:, None, None]
            neg = det < 0
            if neg.any():
                I[neg] = I[neg][:, :, [0, 2, 1]]
            key = (p.get("texture") or "", p.get("shader") or "default")
            gr = self.groups.setdefault(key, {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0, "kind": p.get("kind")})
            gr["pos"].append(P.reshape(-1, 3))
            gr["nor"].append(N.reshape(-1, 3))
            gr["uv"].append(np.tile(np.asarray(p["uv"], np.float32), (k, 1)))
            gr["idx"].append(I.reshape(-1, 3) + gr["n"])
            gr["n"] += k * n
            self.tris += k * len(idx)

    def add_raw(self, pos, nor, uv, idx, texture, shader="default"):
        """geometry already in world UE space"""
        gr = self.groups.setdefault((texture, shader), {"pos": [], "nor": [], "uv": [], "idx": [], "n": 0, "kind": 0})
        gr["pos"].append(np.asarray(pos, np.float64))
        gr["nor"].append(np.asarray(nor, np.float64))
        gr["uv"].append(np.asarray(uv, np.float32))
        gr["idx"].append(np.asarray(idx, np.int64) + gr["n"])
        gr["n"] += len(pos)
        self.tris += len(idx)

    def build(self):
        out = []
        for (tex, shader), gr in self.groups.items():
            if not gr["n"]:
                continue
            pos = xr(np.concatenate(gr["pos"])).astype(np.float32)
            nor = np.concatenate(gr["nor"])
            nor = nor[:, [1, 2, 0]]
            nor = (nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            idx = np.concatenate(gr["idx"]).astype(np.uint32)
            k = len(pos)
            light = np.zeros((k, 4), np.uint8)
            light[:, 3] = 255
            out.append({"pos": pos, "nor": nor, "uv": np.concatenate(gr["uv"]).astype(np.float32),
                        "uv2": np.zeros((k, 2), np.float32), "light": light, "sun": np.full(k, 255, np.uint8),
                        "lmap": "", "idx": idx, "texture": tex, "shader": shader, "material": "",
                        "inst": np.full(len(idx), -1, np.int32), "kind": gr.get("kind")})
        return out


# ------------------------------------------------------------------ landscape
def color_tile(bx, by, size, level):
    """the colour map piece of a landscape component at mip `level` -> (name, uv(x, y)) or (None, None)"""
    q = min(TERRAIN_QUADS, (TERRAIN_QUADS * COLOR_TILE // 8192) << level)    # quads a piece covers
    tx, ty = bx // q, by // q

    def uv(x, y):
        return (bx + x) / q - tx, (by + y) / q - ty
    return f"ue5terrain@{level}_{tx}_{ty}", uv


def add_landscape(B, g, pk, opts, clip=None):
    """landscape components of a package into the builder; clip: UE XY box to keep. -> components added"""
    n = 0
    step = int(opts.get("terrain_step", 1))
    color = opts.get("terrain_color", True) and g.terrain_color() is not None
    for i, name, p, M in light_components(g, pk, r"^LandscapeComponent$"):
        gr = L.landscape_grid(p)
        if gr.size <= 0:
            continue
        q = [0, 0, gr.size, gr.size]
        if clip is not None:
            a, b = (clip[0] - M[3, 0]) / M[0, 0], (clip[2] - M[3, 0]) / M[0, 0]
            c, d = (clip[1] - M[3, 1]) / M[1, 1], (clip[3] - M[3, 1]) / M[1, 1]
            q = [max(0, int(np.floor(min(a, b)))), max(0, int(np.floor(min(c, d)))),
                 min(gr.size, int(np.ceil(max(a, b)))), min(gr.size, int(np.ceil(max(c, d))))]
            if q[2] <= q[0] or q[3] <= q[1]:
                continue
        try:
            hm = g.texture_rgba(pk, p.get("HeightmapTexture"))
        except (ValueError, KeyError, IndexError):
            hm = None
        if hm is None:
            continue
        h = L.heights(gr, hm)
        xs = [v for v in L.axis(gr.size, step) if q[0] <= v <= q[2]]
        ys = [v for v in L.axis(gr.size, step) if q[1] <= v <= q[3]]
        if len(xs) < 2 or len(ys) < 2:
            continue
        # rectangular part: the square chunk function wants n×n, so a clipped piece is built from the full grid rows
        bx, by = int(p.get("SectionBaseX") or 0), int(p.get("SectionBaseY") or 0)
        tex, uvf = color_tile(bx, by, gr.size, 0) if color else ("", None)
        if uvf is None:
            def uvf(x, y):
                return x / gr.size, y / gr.size
        P, N, UV, I = _land_rect(h, np.array(xs), np.array(ys), M, uvf)
        B.add_raw(P, N, UV, I, tex, LAND_SHADER)
        n += 1
    return n


def _land_rect(h, xs, ys, M, uvf):
    X, Y = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
    Z = h[np.ix_(ys, xs)].astype(np.float64)
    hp = np.pad(h.astype(np.float64), 1, mode="edge")
    yy, xx = ys + 1, xs + 1
    dx = (hp[np.ix_(yy, xx + 1)] - hp[np.ix_(yy, xx - 1)]) / 2
    dy = (hp[np.ix_(yy + 1, xx)] - hp[np.ix_(yy - 1, xx)]) / 2
    pc = np.stack([X, Y, Z], -1).reshape(-1, 3)
    nc = np.stack([-dx, -dy, np.ones_like(dx)], -1).reshape(-1, 3)
    R = np.asarray(M)[:3, :3]
    P = pc @ R + np.asarray(M)[3, :3]
    N = nc @ np.linalg.inv(R).T
    u, v = uvf(pc[:, 0], pc[:, 1])
    m, mj = len(xs), len(ys)
    a = (np.arange(m - 1)[None, :] + np.arange(mj - 1)[:, None] * m).reshape(-1)
    b, c = a + 1, a + m
    d = c + 1
    I = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    if np.linalg.det(R) < 0:
        I = I[:, [0, 2, 1]]
    return P, N, np.stack([u, v], 1), I


# ------------------------------------------------------------------ baked foliage
def add_foliage(B, g, pk, world, opts, distinct, keep_at, budget_tris, layer=None, places=None):
    res = {"instances": 0, "distant": 0, "counts": {}, "grass_off": 0, "dropped": 0}
    budget = min(FOLIAGE_TRIS, budget_tris, opts.get("foliage_budget", FOLIAGE_TRIS))
    for i, e in enumerate(pk.exports):
        if g.class_name(e) != "BakedFoliageActor":
            continue
        p = g.export_props(pk, i)
        if not p:
            continue
        ms = F.meshes(p)
        if p.get("bIsDistantTrees") is True:     # camera-facing billboards (the material turns the cards)
            res["distant"] += sum(s["num"] for m in ms for s in m["subs"])
            continue
        root = p.get("RootComponent")
        if "ComponentSectionBaseX" in p or not (isinstance(root, Ref) and root.ref > 0):
            A = transform([float(p.get("ComponentSectionBaseX") or 0) * 100, float(p.get("ComponentSectionBaseY") or 0) * 100, 0],
                          [0, 0, 0], [1, 1, 1])
        else:
            A = world(root.ref - 1)
        extent = float(p.get("ComponentSizeQuads") or 0) * 100 or 25400.0
        sp = F.span(ms, pk.bulk)
        if not sp:
            continue
        data = g.read_level_bulk(pk, sp[0], sp[1])
        placed = []
        for m in ms:
            side = max(1, int(round(np.sqrt(m["subs"][0]["cells"] if m["subs"] else 1))))
            lst = []
            for s in m["subs"]:
                if s["bulk"] >= len(pk.bulk) or not s["num"]:
                    continue
                off, _d, size, _f = pk.bulk[s["bulk"]]
                T = F.sub_transforms(s, data[off - sp[0]:off - sp[0] + size], extent / side)
                W = T @ A
                keep = keep_at(W[:, 3, :3])
                if keep.any():
                    lst.append(W[keep])
            placed.append(np.concatenate(lst) if lst else np.zeros((0, 4, 4)))

        def count(t):
            return sum(len(pl) for m, pl in zip(ms, placed) if m["type"] == t)
        types = set(opts.get("foliage") or (["TreeBakedFoliage", "BushBakedFoliage"] +
                                            (["GrassBakedFoliage"] if count("GrassBakedFoliage") <= 20000 else [])))
        if "GrassBakedFoliage" not in types:
            res["grass_off"] += count("GrassBakedFoliage")
        use = [(m, pl) for m, pl in zip(ms, placed) if m["type"] in types and len(pl)]
        if B is None:                  # placements only (the transfer): every instance, no budget
            for m, pl in use:
                places.append({"mesh": m["mesh"], "export": None, "ovr": (), "M": pl, "layer": m["type"], "spline": None})
                res["instances"] += len(pl)
                res["counts"][m["type"]] = res["counts"].get(m["type"], 0) + len(pl)
            continue
        parts = [g.mesh_parts(m["mesh"], None, (), max(FOLIAGE_LOD[m["type"]], opts.get("mesh_lod", 0))) for m, _pl in use]

        def tris_of(ps):
            return sum(len(x["idx"]) for x in ps or [] if not x.get("hidden"))
        keep_of = {}
        for t in F.TYPES:      # trees first, then bushes, then grass; a type over the rest is thinned out evenly
            want = sum(tris_of(ps) * len(pl) for (m, pl), ps in zip(use, parts) if m["type"] == t)
            keep_of[t] = max(0, budget) / want if want > budget else 1.0
            budget -= min(want, max(0, budget))
        for (m, pl), ps in zip(use, parts):
            if not ps:
                continue
            keep = keep_of.get(m["type"], 1.0)
            if keep < 1:
                sel = np.floor(np.arange(1, len(pl) + 1) * keep) > np.floor(np.arange(len(pl)) * keep)
                res["dropped"] += int((~sel).sum())
                pl = pl[sel]
            if not len(pl):
                continue
            distinct.add(m["mesh"])
            B.add(ps, pl, layer or m["type"])
            if places is not None:
                places.append({"mesh": m["mesh"], "export": None, "ovr": (), "M": pl, "layer": layer or m["type"],
                               "spline": None})
            res["instances"] += len(pl)
            res["counts"][m["type"]] = res["counts"].get(m["type"], 0) + len(pl)
    return res


# ------------------------------------------------------------------ a level
def load_map(g, pk, opts=None, progress=None):
    """a level package -> r (the viewer's level dict: meshes in X-Ray axes, info, placements)"""
    opts = dict(opts or {})
    area = opts.get("area")
    build = opts.get("build", True)
    lights = opts.get("lights")          # a list to gather light components into (the transfer)
    margin = float(opts.get("margin", 1000.0))
    cells = [(pk, grid_of(pk.name), opts.get("clip"))]
    if area:
        for p2, grid in area[0]:
            cells.append((p2, grid, area[1]))

    def in_clip(xyz, clip, margin=0.0):
        xyz = np.asarray(xyz).reshape(-1, 3)
        if clip is None:
            return np.ones(len(xyz), bool)
        return (xyz[:, 0] >= clip[0] - margin) & (xyz[:, 0] <= clip[2] + margin) & \
               (xyz[:, 1] >= clip[1] - margin) & (xyz[:, 1] <= clip[3] + margin)
    groups = {}
    splines = []
    st = {"no_mesh": 0, "bad_inst": 0, "unreadable": 0, "components": 0, "instances": 0}
    worlds = {}
    for ci, (cp, grid, clip) in enumerate(cells):
        if progress:
            progress(ci, len(cells) + 2, cp.name.rsplit("/", 1)[-1])
        comps, world = component_world(g, cp)
        worlds[id(cp)] = world

        def layer_of(cls):
            return grid if area else cls
        for c in comps:
            if lights is not None and c["cls"] in LIGHT_CLASSES and "error" not in c:
                W = world(c["index"])
                if c["props"].get("bVisible") is not False and in_clip(W[3, :3], clip)[0]:
                    lights.append({"cls": c["cls"], "M": W, "props": c["props"], "name": c["name"]})
                continue
            if not MESH_CLASS.search(c["cls"]) and c["cls"] != "SplineMeshComponent":
                continue
            if "error" in c:
                st["unreadable"] += 1
                continue
            pr = c["props"]
            frm = c["frm"]
            mesh = g.ref_target(frm.get("StaticMesh", cp), pr.get("StaticMesh"))
            if not mesh:
                st["no_mesh"] += 1
                continue
            if pr.get("bVisible") is False or pr.get("bHiddenInGame") is True:
                continue
            ovr = []
            for o in pr.get("OverrideMaterials") or []:
                # dynamic material instances made in the level (exports) are not assets: the mesh's own material
                t = g.ref_target(frm.get("OverrideMaterials", cp), o)
                ovr.append(t[0] if t and t[2] is None else None)
            W = world(c["index"])
            pivot_near = bool(in_clip(W[3, :3], clip, margin)[0])
            if c["cls"] == "SplineMeshComponent":
                if pivot_near:
                    splines.append((c, mesh, tuple(ovr), W, layer_of(c["cls"])))
                    st["components"] += 1
                    st["instances"] += 1
                continue
            key = (mesh[0], mesh[2], tuple(ovr))
            gr = groups.setdefault(key, {"mesh": mesh, "ovr": tuple(ovr), "M": [], "layer": []})
            st["components"] += 1
            if "Instanced" in c["cls"]:
                lst = packed_instances(c["r"], int(pr.get("NumCustomDataFloats") or 0))
                if lst is None:
                    st["bad_inst"] += 1
                    continue
                Ms = lst @ W
                Ms = Ms[in_clip(Ms[:, 3, :3], clip, margin)]
                gr["M"].append(Ms)
                gr["layer"] += [layer_of(c["cls"])] * len(Ms)
                st["instances"] += len(Ms)
            elif pivot_near:
                gr["M"].append(W[None])
                gr["layer"].append(layer_of(c["cls"]))
                st["instances"] += 1
    B = Builder()
    places = []
    distinct = set()
    missing, first_missing = 0, None
    lod = int(opts.get("mesh_lod", 0))
    for gr in groups.values():
        if not gr["M"]:
            continue
        Ms = np.concatenate(gr["M"])
        if not len(Ms):
            continue
        place = {"mesh": gr["mesh"][0], "export": gr["mesh"][2], "ovr": gr["ovr"], "M": Ms,
                 "layer": gr["layer"][0] if gr["layer"] else "", "spline": None}
        if not build:
            places.append(place)
            continue
        parts = g.mesh_parts(gr["mesh"][0], gr["mesh"][2], gr["ovr"], lod)
        if not parts or all(p.get("hidden") for p in parts):
            missing += 1
            first_missing = first_missing or gr["mesh"][0]
            continue
        distinct.add(gr["mesh"][0])
        B.add(parts, Ms)
        places.append(place)
    for c, mesh, ovr, W, layer in splines:
        place = {"mesh": mesh[0], "export": mesh[2], "ovr": ovr, "M": W[None], "layer": layer,
                 "spline": S.params(c["props"])}
        if not build:
            places.append(place)
            continue
        parts = g.mesh_parts(mesh[0], mesh[2], ovr, lod)
        if not parts:
            missing += 1
            first_missing = first_missing or mesh[0]
            continue
        distinct.add(mesh[0])
        bent = S.bend([p for p in parts if not p.get("hidden")], S.params(c["props"]))
        B.add(bent, W[None])
        places.append(place)
    if progress:
        progress(len(cells), len(cells) + 2, "foliage")
    fol = {"instances": 0, "distant": 0, "counts": {}, "grass_off": 0, "dropped": 0}
    for cp, grid, clip in cells:
        f = add_foliage(B if build else None, g, cp, worlds[id(cp)], opts, distinct, lambda xyz, clip=clip: in_clip(xyz, clip),
                        max(1_500_000, TOTAL_TRIS - B.tris), grid if area else None, places)
        for k in ("instances", "distant", "grass_off", "dropped"):
            fol[k] += f[k]
        for k, v in f["counts"].items():
            fol["counts"][k] = fol["counts"].get(k, 0) + v
    # landscape: of this cell, or of the terrain cells under its content
    if progress:
        progress(len(cells) + 1, len(cells) + 2, "landscape")
    terrain = add_landscape(B, g, pk, opts) if opts.get("landscape", True) and build else 0
    terrain_cells = 0
    if build and not terrain and opts.get("terrain_for") and (st["components"] or fol["instances"]):
        if area:
            box = list(area[1])
            margin = 0.0
        else:
            pts = [pl["M"][:, 3, :3] for pl in places if len(pl["M"])]
            if pts:
                xyz = np.concatenate(pts)
                box = [xyz[:, 0].min(), xyz[:, 1].min(), xyz[:, 0].max(), xyz[:, 1].max()]
            else:
                box = None
            margin = max(2000.0, 0.15 * max(box[2] - box[0], box[3] - box[1])) if box else 0
        if box:
            clip = (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
            for t in opts["terrain_for"](clip):
                k = add_landscape(B, g, t, opts, clip)
                if k:
                    terrain += k
                    terrain_cells += 1
    meshes = B.build()
    if not build:
        return {"meshes": [], "placements": places, "info": [], "foliage": fol["instances"], "components": st["components"],
                "instances_n": st["instances"], "missing": missing}
    if not meshes and not opts.get("allow_empty"):
        skip = re.compile(r"^(Level|Model|World|WorldSettings|NavigationSystemModuleConfig|SceneComponent|BodySetup)$")
        other = sorted({g.class_name(e) or "Blueprint" for e in pk.exports} - {None})
        other = [c for c in other if not skip.match(c)]
        if fol["distant"]:
            raise ValueError(f"В ячейке только дальние деревья-билборды ({fol['distant']}): они разворачиваются к камере "
                             "в материале игры. Деревья этого места — в ячейке BakedFoliageGridNonDistantTrees с теми же "
                             "координатами")
        raise ValueError("В ячейке нет статичных мешей" + (f" (есть: {', '.join(other[:6])})" if other else " — она пустая"))
    info = [f"Ячейка: {pk.name.rsplit('/', 1)[-1]}"]
    if area and area[0]:
        bx = area[1]
        info.append(f"Район {round((bx[2] - bx[0]) / 100)}×{round((bx[3] - bx[1]) / 100)} м, ещё ячейки: "
                    + ", ".join(p.name.rsplit("/", 1)[-1] for p, _g in area[0]))
    info.append(f"Компонентов с мешами: {st['components']}, размещений: {st['instances']}, разных мешей: {len(distinct)}, "
                f"треугольников: {int(B.tris)}")
    names = {"TreeBakedFoliage": "деревья", "BushBakedFoliage": "кусты", "GrassBakedFoliage": "трава"}
    if fol["distant"]:
        info.append(f"Дальние деревья-билборды не показаны: {fol['distant']}")
    if fol["instances"]:
        extra = []
        if fol["grass_off"]:
            extra.append(f"трава не показана ({fol['grass_off']})")
        if fol["dropped"]:
            extra.append(f"прорежено {fol['dropped']}")
        info.append(f"Запечённая растительность: {fol['instances']} ("
                    + ", ".join(f"{names[k]} {v}" for k, v in fol["counts"].items()) + ")"
                    + (f"; {', '.join(extra)}" if extra else ""))
    if terrain:
        info.append(f"Ландшафт: компонентов {terrain}"
                    + (f" из ячеек сетки ландшафта ({terrain_cells})" if terrain_cells else ""))
    if st["no_mesh"]:
        info.append(f"Компонентов без меша в уровне (меш задан в Blueprint): {st['no_mesh']}")
    if st["bad_inst"]:
        info.append(f"Компонентов с нераспознанными экземплярами: {st['bad_inst']}")
    if st["unreadable"]:
        info.append(f"Нечитаемых компонентов: {st['unreadable']}")
    if missing:
        info.append(f"Не загружено мешей: {missing} ({first_missing})")
    return {"meshes": meshes, "info": info, "placements": places, "tris": int(B.tris), "terrain": terrain,
            "foliage": fol["instances"], "components": st["components"], "instances_n": st["instances"]}


def hlod_actors(g, pk, lod=0):
    """HLOD actors (WorldPartitionHLOD) of an HLOD cell: merged, simplified meshes standing in for one source cell
    (world-space vertices) -> [{name, source_grid, source_cell, meshes, tris}]"""
    comps = {i: (nm, p, M) for i, nm, p, M in light_components(g, pk, r"StaticMeshComponent$")}
    out = []
    for i, e in enumerate(pk.exports):
        if g.class_name(e) != "WorldPartitionHLOD":
            continue
        p = g.export_props(pk, i)
        m = re.search(r"_L(\d+)X(-?\d+)Y(-?\d+)(?:_|$)", e.name)
        grid = str((p or {}).get("SourceRuntimeGridName") or "")
        if not p or not m or not grid:
            continue
        B = Builder()
        for ref in p.get("InstanceComponents") or []:
            c = comps.get(ref.ref - 1) if isinstance(ref, Ref) and ref.ref > 0 else None
            if c is None or c[1].get("bVisible") is False or c[1].get("bHiddenInGame") is True:
                continue
            mesh = g.ref_target(pk, c[1].get("StaticMesh"))
            parts = g.mesh_parts(mesh[0], mesh[2], (), lod) if mesh else None
            if parts:
                B.add(parts, c[2][None])
        ms = B.build()
        if ms:
            out.append({"name": e.name, "source_grid": grid, "source_cell": f"{grid}_L{m.group(1)}_X{m.group(2)}Y{m.group(3)}",
                        "meshes": ms, "tris": int(B.tris)})
    return out
