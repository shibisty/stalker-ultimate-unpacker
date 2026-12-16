"""Compiled level -> X-Ray SDK scene in rawdata (what the level editor saves and xrLC builds from):

* rawdata/levels/<name>.level                   - the scene (LTX)
* rawdata/levels/<name>/scene_object.part        - placed objects (LTX)
* rawdata/objects/levels/<name>/<name>_sector_N.object  - the static geometry of each sector
* rawdata/objects/levels/<name>/<name>_collision.object - collision without render geometry (invisible walls)
* rawdata/objects/levels/<name>/mu/<name>_mu_N.object   - every multiple-usage model (trees, props) once, in model
  space; the scene places each copy with its position, rotation and scale.

What the compiled level does not keep is guessed: the game material of a surface from the collision faces under it,
the xrLC shader from the shader library by what the surface does (lightmap or vertex light, collides or not).
Lightmaps and vertex light are not decompiled: xrLC computes them again."""
import os
import struct

import numpy as np

from . import cform as cf_mod, level, raycast, sdk
from .xform import decompose
from .ogf import chunks as ogf_chunks

SECTORS, VISUALS = 8, 3
O_HEADER, O_CHILDREN_L = 1, 10
MT_HIERRARHY, MT_LOD = 1, 6


class DecompileError(ValueError):
    pass


def _visual_tree(level_data):
    """Sector of each visual (by the sectors' root visuals and the hierarchy links)."""
    top = ogf_chunks(level_data)
    vis = level.chunk_list(top[VISUALS])
    children = {}
    for k, v in enumerate(vis):
        sub = ogf_chunks(v)
        if O_CHILDREN_L in sub and O_HEADER in sub and sub[O_HEADER][1] in (MT_HIERRARHY, MT_LOD):
            ch = sub[O_CHILDREN_L]
            n = struct.unpack_from("<I", ch, 0)[0]
            children[k] = list(struct.unpack_from(f"<{n}I", ch, 4))
    sector_of = {}
    if SECTORS in top:
        for si, sec in enumerate(level.chunk_list(top[SECTORS])):
            sc = ogf_chunks(sec)
            if 2 not in sc:
                continue
            stack = [struct.unpack_from("<I", sc[2], 0)[0]]
            while stack:
                v = stack.pop()
                if v in sector_of:
                    continue
                sector_of[v] = si
                stack += children.get(v, [])
    return sector_of


def _pick_xrlc(lib, collision, vertex, rendering=True):
    """The xrLC shader for what a surface does; the plain 'default' family first."""
    best = None
    for s in lib:
        if s["collision"] == collision and s["rendering"] == rendering and s["vertex"] == vertex:
            score = (s["name"] == "default", s["name"].startswith("def_shaders\\def_"), -len(s["name"]))
            if best is None or score > best[0]:
                best = (score, s["name"])
    if best:
        return best[1]
    return "default" if rendering else "def_shaders\\def_kolizion"


def _materials(mesh_cf, cf_faces, tris):
    """Collision face under each render triangle (along its normal, a few centimetres) -> (material, hit mask)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    cen = (a + b + c) / 3
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    mat = np.full(len(tris), -1, np.int64)
    for sign in (1, -1):
        o = cen + n * 0.05 * sign
        t, tri = mesh_cf.cast(o, -n * sign, 0.12)
        hit = (tri >= 0) & (mat < 0)
        mat[hit] = cf_faces[tri[hit], 3] & 0x3FFF
    return mat, mat >= 0


def decompile(read, level_dir, out_root, progress=None):
    """read(path from the gamedata root) -> bytes or None; level_dir: 'levels/<name>/'; out_root: the rawdata folder.
    -> report dict."""
    def step(i, n, what):
        if progress:
            progress(i, n, what)
    name = level_dir.rstrip("/").split("/")[-1]
    lv = read(level_dir + "level")
    geom = read(level_dir + "level.geom")
    if lv is None or geom is None:
        raise DecompileError("level / level.geom not found")
    step(0, 6, "geometry")
    r = level.parse(lv, geom, keep_visuals=True)
    sector_of = _visual_tree(lv)
    shaders = r["shader_names"]
    lib = sdk.read_xrlc_shaders(read("shaders_xrlc.xr") or b"")
    mtl_names = sdk.read_gamemtl_names(read("gamemtl.xr") or b"")
    cfd = read(level_dir + "level.cform")
    step(1, 6, "collision")
    if cfd is not None:
        _ver, cv, cfaces, _st = cf_mod.parse(cfd)
        mesh_cf = raycast.Mesh(cv, cfaces[:, :3])
    else:
        cv = cfaces = mesh_cf = None

    def mtl_name(i):
        return mtl_names[i] if 0 <= i < len(mtl_names) else "default"

    obj_dir = os.path.join(out_root, "objects", "levels", name)
    os.makedirs(os.path.join(obj_dir, "mu"), exist_ok=True)
    ref_prefix = f"levels\\{name}\\"
    sector_names = {}
    report = {"sectors": 0, "static_tris": 0, "mu_models": 0, "mu_placed": 0, "collision_only": 0, "objects": []}
    scene = []        # (object name in the scene, reference, matrix)

    # ---- static geometry, an object per sector
    step(2, 6, "sectors")
    by_sector = {}
    for g in r["visuals_geo"]:
        by_sector.setdefault(sector_of.get(g["visual"], -1), []).append(g)
    render_tris = []
    for si, items in sorted(by_sector.items()):
        surf_of, surfaces, meshes = {}, [], []
        P, N, UV, F, S = [], [], [], [], []
        base = 0
        for g in items:
            sh, tex, lmap = level.split_shader(shaders[g["shader"]] if g["shader"] < len(shaders) else "")
            key = (sh, tex, bool(lmap))
            idx = np.asarray(g["idx"], np.int64)
            pos = np.asarray(g["pos"], np.float32)
            tris = pos[idx].astype(np.float64)
            render_tris.append(tris)
            if mesh_cf is not None:
                mat, hit = _materials(mesh_cf, cfaces, tris)
            else:
                mat, hit = np.zeros(len(idx), np.int64), np.ones(len(idx), bool)
            # a surface per shader, texture, lighting and collision
            coll = bool(hit.mean() > 0.5)
            mats = mat[mat >= 0]
            mname = mtl_name(int(np.bincount(mats).argmax())) if len(mats) else "default"
            key = key + (coll, mname)
            if key not in surf_of:
                surf_of[key] = len(surfaces)
                surfaces.append({"name": f"{os.path.basename(tex.replace(chr(92), '/')) or 'surface'}_{len(surfaces)}",
                                 "shader": sh or "default", "texture": tex,
                                 "xrlc": _pick_xrlc(lib, coll, not lmap), "gamemtl": mname,
                                 "two_sided": False})
            P.append(pos)
            N.append(np.asarray(g["nor"], np.float32))
            UV.append(np.asarray(g["uv"], np.float32))
            F.append(idx + base)
            S.append(np.full(len(idx), surf_of[key]))
            base += len(pos)
        if not P:
            continue
        mesh = {"name": "sector", "pos": np.concatenate(P), "nor": np.concatenate(N), "uv": np.concatenate(UV),
                "faces": np.concatenate(F), "surface": np.concatenate(S)}
        oname = f"{name}_sector_{si if si >= 0 else 'misc'}"
        with open(os.path.join(obj_dir, oname + ".object"), "wb") as f:
            f.write(sdk.write_object([mesh], surfaces))
        report["sectors"] += 1
        if si >= 0:
            sector_names[si] = oname
        report["static_tris"] += len(mesh["faces"])
        report["objects"].append(oname)
        scene.append((oname, ref_prefix + oname, np.eye(4)))

    # ---- collision that no render geometry covers (invisible walls, simplified blockers)
    step(3, 6, "collision only")
    if mesh_cf is not None and render_tris:
        rt = np.concatenate(render_tris)
        rv = rt.reshape(-1, 3).astype(np.float32)
        mu_tris = []
        for I in r["instances"]:
            M = np.asarray(I["matrix"], np.float64)
            for p in I["parts"]:
                mu_tris.append((p["pos0"][np.asarray(p["idx"], np.int64)].astype(np.float64) @ M[:3, :3]) + M[3, :3])
        allr = np.concatenate([rt] + mu_tris) if mu_tris else rt
        rv = allr.reshape(-1, 3).astype(np.float32)
        mesh_r = raycast.Mesh(rv, np.arange(len(rv), dtype=np.uint32).reshape(-1, 3))
        ct = cv[cfaces[:, :3]].astype(np.float64)
        a, b, c = ct[:, 0], ct[:, 1], ct[:, 2]
        cen = (a + b + c) / 3
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        covered = np.zeros(len(ct), bool)
        for sign in (1, -1):
            t, tri = mesh_r.cast(cen + n * 0.15 * sign, -n * sign, 0.35)
            covered |= tri >= 0
        lone = np.nonzero(~covered)[0]
        if len(lone):
            used, inv = np.unique(cfaces[lone, :3], return_inverse=True)
            mats = np.array([mtl_name(int(m)) for m in (cfaces[lone, 3] & 0x3FFF)])
            surfaces, surf = [], np.zeros(len(lone), np.int64)
            for k, m in enumerate(np.unique(mats)):
                surf[mats == m] = k
                surfaces.append({"name": f"collision_{k}", "shader": "default", "texture": "",
                                 "xrlc": _pick_xrlc(lib, True, True, rendering=False), "gamemtl": str(m)})
            mesh = {"name": "collision", "pos": cv[used], "nor": None, "uv": np.zeros((len(used), 2), np.float32),
                    "faces": inv.reshape(-1, 3), "surface": surf}
            oname = f"{name}_collision"
            with open(os.path.join(obj_dir, oname + ".object"), "wb") as f:
                f.write(sdk.write_object([mesh], surfaces))
            report["collision_only"] = len(lone)
            report["objects"].append(oname)
            scene.append((oname, ref_prefix + oname, np.eye(4)))

    # ---- multiple-usage models: each once, placed as many times as the level has them
    step(4, 6, "props")
    models = {}
    for I in r["instances"]:
        models.setdefault(I["model"], []).append(I)
    for mid, insts in sorted(models.items()):
        I0 = insts[0]
        surfaces, P, N, UV, F, S = [], [], [], [], [], []
        base = 0
        M0 = np.asarray(I0["matrix"], np.float64)
        for p in I0["parts"]:
            sh, tex, _lm = level.split_shader(shaders[p["shader"]] if p["shader"] < len(shaders) else "")
            idx = np.asarray(p["idx"], np.int64)
            mname, coll = "default", False
            if mesh_cf is not None:
                world = (p["pos0"][idx].astype(np.float64) @ M0[:3, :3]) + M0[3, :3]
                mat, hit = _materials(mesh_cf, cfaces, world)
                mats = mat[mat >= 0]
                coll = bool(hit.mean() > 0.3)
                if len(mats):
                    mname = mtl_name(int(np.bincount(mats).argmax()))
            surfaces.append({"name": f"{os.path.basename(tex.replace(chr(92), '/')) or 'surface'}_{len(surfaces)}",
                             "shader": sh or "default", "texture": tex, "xrlc": _pick_xrlc(lib, coll, True),
                             "gamemtl": mname, "two_sided": False})
            P.append(p["pos0"])
            N.append(p["nor0"])
            UV.append(np.asarray(p.get("uv0"), np.float32) if p.get("uv0") is not None else np.zeros((len(p["pos0"]), 2), np.float32))
            F.append(idx + base)
            S.append(np.full(len(idx), len(surfaces) - 1))
            base += len(p["pos0"])
        if not P:
            continue
        mesh = {"name": "mesh", "pos": np.concatenate(P), "nor": np.concatenate(N), "uv": np.concatenate(UV),
                "faces": np.concatenate(F), "surface": np.concatenate(S)}
        oname = f"{name}_mu_{mid}"
        with open(os.path.join(obj_dir, "mu", oname + ".object"), "wb") as f:
            f.write(sdk.write_object([mesh], surfaces, flags=sdk.EO_MULTIPLE_USAGE))
        report["mu_models"] += 1
        for I in insts:
            scene.append((f"{oname}_{I['id']}", ref_prefix + "mu\\" + oname, np.asarray(I["matrix"], np.float64)))
            report["mu_placed"] += 1

    # ---- the scene
    step(5, 6, "scene")
    g = sdk.guid()
    lvl_dir = os.path.join(out_root, "levels", name)
    os.makedirs(lvl_dir, exist_ok=True)
    with open(os.path.join(out_root, "levels", name + ".level"), "wb") as f:
        f.write(sdk.level_ltx(name, g).bytes())
    part = sdk.part_ltx(g)
    for k, (oname, ref, M) in enumerate(scene):
        pos, hpb, scale = decompose(M)
        sect = f"object_{k}"
        part.w(sect, "clsid", 2)
        part.w(sect, "co_flags", 0)
        part.w(sect, "name", oname)
        part.w(sect, "position", sdk.fvec(pos))
        part.w(sect, "rotation", sdk.fvec((hpb[1], hpb[0], hpb[2])))
        part.w(sect, "scale", sdk.fvec(scale))
        part.w(sect, "version", 0x12)
        part.w(sect, "reference_name", ref)
        part.w(sect, "flags", 0)
    part.w("main", "objects_count", len(scene))
    part.w("main", "version", 0)
    part.w("main", "flags", 0)
    with open(os.path.join(lvl_dir, "scene_object.part"), "wb") as f:
        f.write(part.bytes())
    report["scene_objects"] = len(scene)
    # ---- the other parts
    from . import decompile_parts as dp
    parts = {}
    L, report["lights"] = dp.lights(lv, g)
    parts["light.part"] = L.bytes()
    L, report["glows"] = dp.glows(lv, shaders, g)
    parts["glow.part"] = L.bytes()
    S, report["sectors_part"], P, report["portals"] = dp.sectors_portals(lv, sector_names, g)
    parts["sector.part"], parts["portal.part"] = S.bytes(), P.bytes()
    allspawn = read("spawns/all.spawn")
    report["ways"] = 0
    if allspawn is not None:
        try:
            from . import game_graph, spawn as spawn_mod
            top = {c: (o, s) for c, o, s in spawn_mod._chunks(allspawn, 0, len(allspawn)) or []}
            graph = game_graph.GameGraph(allspawn[top[4][0]:top[4][0] + top[4][1]]) if 4 in top else \
                game_graph.GameGraph(read("game.graph")) if read("game.graph") else None
            lvinfo = graph.level(name) if graph is not None else None
            if lvinfo is not None:
                lvl_of = graph.level_of()

                def on_level(p):
                    gvs = [pt[4] for pt in p["points"] if pt[4] < len(lvl_of)]
                    return bool(gvs) and sum(lvl_of[v] == lvinfo["id"] for v in gvs) * 2 >= len(gvs)
                L, report["ways"] = dp.ways(dp.patrol_paths(allspawn), on_level, g)
                parts["way.part"] = L.bytes()
                objs = spawn_mod.all_spawn(allspawn)

                def obj_on_level(o):
                    ref = spawn_mod.state_refs(allspawn, o)
                    if ref is None:
                        return False
                    gv = struct.unpack_from("<H", allspawn, ref["graph"])[0]
                    return gv < len(lvl_of) and lvl_of[gv] == lvinfo["id"]
                lspawn = read(level_dir + "level.spawn")
                if lspawn is not None and spawn_mod.level_spawn(lspawn):
                    # the level's own spawn as the editor built it: graph points with their names
                    L, counts, unknown = dp.spawns(lspawn, spawn_mod.level_spawn(lspawn), lambda o: True, g)
                    report["spawn_source"] = "level.spawn"
                else:
                    L, counts, unknown = dp.spawns(allspawn, objs, obj_on_level, g, graph, lvinfo["id"])
                    report["spawn_source"] = "all.spawn"
                parts["spawn.part"] = L.bytes()
                report["spawn"] = sum(counts.values())
                report["spawn_graph_points"] = counts.get("CSE_ALifeGraphPoint", 0)
                report["spawn_unknown"] = dict(unknown)
        except Exception as e:  # noqa: BLE001 - the scene goes without ways
            report["ways_error"] = str(e)
    if "spawn.part" not in parts:
        from . import spawn as spawn_mod
        lspawn = read(level_dir + "level.spawn")
        if lspawn is not None and spawn_mod.level_spawn(lspawn):
            L, counts, unknown = dp.spawns(lspawn, spawn_mod.level_spawn(lspawn), lambda o: True, g)
            parts["spawn.part"] = L.bytes()
            report.update(spawn=sum(counts.values()), spawn_source="level.spawn", spawn_unknown=dict(unknown),
                          spawn_graph_points=counts.get("CSE_ALifeGraphPoint", 0))
    ai_data = read(level_dir + "level.ai")
    report["ai_nodes"] = 0
    if ai_data is not None:
        from .ai_map import LevelAI
        ai = LevelAI(ai_data)
        parts["ai_map.part"] = dp.ai_map(ai, g)
        report["ai_nodes"] = ai.count
    ps = read(level_dir + "level.ps_static")
    report["particles"] = 0
    if ps is not None:
        try:
            L, report["particles"] = dp.particles(ps, g)
            parts["ps.part"] = L.bytes()
        except (ValueError, struct.error) as e:
            report["particles_error"] = str(e)
    det = read(level_dir + "level.details")
    report["detail_models"] = 0
    if det is not None:
        try:
            parts["detail_object.part"], report["detail_models"] = dp.details(det, obj_dir, ref_prefix, g)
        except (ValueError, struct.error, IndexError) as e:
            report["details_error"] = str(e)
    for fn, data in parts.items():
        with open(os.path.join(lvl_dir, fn), "wb") as f:
            f.write(data)
    step(6, 6, "done")
    return report
