"""Export of an SDK scene into its compiled level (the "To the game" button of the SDK view).

The scene is compared with the compiled level it was decompiled from:
* static objects (pieces of the level's geometry): matched to the same cut of the compiled geometry
  (static_export.components) by triangle count and shape; one that stands elsewhere now is moved in level.geom
  (and level.geomx), its collision with it;
* props (<level>_mu_<model>_<n>): the compiled level's prop n gets the scene object's placement;
* spawn objects: by name - moved ones are moved in level.spawn / all.spawn, placed ones appended.
Then the AI grid around what moved is rebuilt (and the graph step after it), and the usual export dialog writes it all."""
import re

import numpy as np

from ..core import spawn
from .i18n import tr


def graph_points_of(edit, read, level_dir, gps):
    """The level's graph points as the scene has them, when it added or deleted some -> points for
    graph_edit.rebuild_level, or None (the same points: nothing to build). A scene point is the game's when its name
    is the name of a graph point of the game's level.spawn (SoC; found by that one's place) or, without level.spawn,
    when it stands where the game's point is; the game's points the scene does not have any more are deleted."""
    kind, g, _a = edit._graph_source()
    lv = g.level(edit.name)
    if lv is None:
        return None
    vs = [int(v) for v in g.level_vertices(lv["id"])]
    lp = g.vertices["lp"]
    base_at = {}
    lsp = read(level_dir + "level.spawn")
    for o in spawn.level_spawn(lsp) if lsp else []:
        if o["section"] == "graph_point":
            base_at.setdefault(o["name"], np.asarray(o["pos"], np.float64))

    def vertex_at(p):
        if not vs:
            return None
        d = np.abs(lp[vs] - np.asarray(p, np.float32)).max(1)
        i = int(d.argmin())
        return vs[i] if d[i] < 2e-3 else None
    alive = [I for I in gps if not I.get("deleted")]
    of_v, new = {}, []
    for I in alive:
        if base_at:
            p0 = base_at.get(I.get("name"))
            v = vertex_at(p0) if p0 is not None else None
            if p0 is None:
                new.append(I)
        else:
            v = vertex_at(np.asarray(I["matrix0"], np.float64)[3, :3])
            if v is None:
                new.append(I)
        if v is not None:
            of_v.setdefault(v, I)
    if base_at:                                     # a point of the graph the scene never had (no name): kept
        named = {vertex_at(p) for p in base_at.values()}
        gone = [v for v in vs if v in named and v not in of_v]
    else:
        gone = [v for v in vs if v not in of_v]
    if not new and not gone:
        return None
    pts = []
    for v in vs:
        if v in gone:
            continue
        I = of_v.get(v)
        pts.append({"old": v, "pos": np.asarray(I["matrix"], np.float64)[3, :3] if I is not None else lp[v]})
    for I in new:
        spd = I.get("spawndata") or {}
        try:
            types = bytes(int(spd.get(f"{k:06d}", 0)) & 255 for k in range(20, 24))
        except ValueError:
            types = b"\x01\x00\x00\x00"
        pts.append({"old": None, "pos": np.asarray(I["matrix"], np.float64)[3, :3], "types": types})
    return pts


def prepare(read, level_dir, scene, progress=None, rebuild_ai=True, terrain=None):
    """read(path from the compiled level's gamedata root); scene: the SDK view's instances.
    -> {"instances", "edited", "edit", "counts", "notes"}  (in a worker thread)"""
    from ..core import level_edit, static_export as se

    def step(i, n, what):
        if progress:
            progress(i, n, what)
    name = level_dir.rstrip("/").split("/")[-1]
    step(0, 7, tr("ge.reading"))
    lv, geom = read(level_dir + "level"), read(level_dir + "level.geom")
    if lv is None or geom is None:
        raise ValueError(level_dir + "level / level.geom: " + tr("exp.missing"))
    lv, reordered = se.fix_order(lv)        # a level written by an earlier version may hold children after parents
    geomx = read(level_dir + "level.geomx")
    step(1, 7, tr("ge.cutting"))
    comps, rows, P, parsed = se.components(lv, geom)
    instances = parsed["instances"]                 # the compiled props: kind "prop", matrix0 as in the file
    edited = set()
    counts = {"static": 0, "props": 0, "spawn": 0}
    notes = []
    step(2, 7, tr("ge.matching"))
    # ---- static objects
    mu_re = re.compile(re.escape(name) + r"_mu_\d+_(\d+)$", re.I)
    statics = [I for I in scene if I.get("kind") == "sdk" and not I.get("marker") and not I.get("placed")
               and I.get("parts") and not mu_re.search(I.get("name", ""))
               and not I.get("name", "").lower().endswith("_collision")       # collision only: no render geometry
               and "/mu/" not in (I.get("visual") or "").replace("\\", "/").lower()]
    groups = {}
    for I in statics:
        pts = np.concatenate([p["pos0"] for p in I["parts"]])
        tris = sum(len(p["idx"]) for p in I["parts"])
        key = tris
        groups.setdefault(key, []).append((I, pts.min(0), pts.max(0)))
    used = set()
    moves, pseudo = [], []
    removed_statics = []                     # indices into moves: pieces deleted in the scene (shrunk to nothing)
    for tris, items in groups.items():
        cand = [i for i, c in enumerate(comps) if c["tris"] == tris]
        pending = []
        for I, lo, hi in items:              # unmoved ones first: they take the piece they stand on
            same = [i for i in cand if i not in used and np.allclose(comps[i]["lo"], lo, atol=0.01)
                    and np.allclose(comps[i]["hi"], hi, atol=0.01)]
            M = np.asarray(I.get("matrix0") if I.get("deleted") else I["matrix"], np.float64)
            exact = [i for i in same if np.allclose(comps[i]["origin"], M[3, :3], atol=2e-3)
                     and np.allclose(M[:3, :3], np.eye(3), atol=1e-5)]
            if exact and not I.get("deleted"):
                used.add(exact[0])
            else:
                pending.append((I, exact + [i for i in same if i not in exact]))
        for I, same in pending:
            free = [i for i in same if i not in used]
            if not free:
                continue
            M = np.asarray(I.get("matrix0") if I.get("deleted") else I["matrix"], np.float64)
            ci = min(free, key=lambda i: float(np.linalg.norm(comps[i]["origin"] - M[3, :3])))
            used.add(ci)
            M0 = np.eye(4)
            M0[3, :3] = comps[ci]["origin"]
            if I.get("deleted"):             # gone from the scene: its triangles shrunk onto one point
                M = np.diag([1e-4, 1e-4, 1e-4, 1.0])
                M[3, :3] = comps[ci]["origin"]
                removed_statics.append(len(moves))
                counts["static_removed"] = counts.get("static_removed", 0) + 1
                counts["static"] -= 1
            moves.append((ci, np.linalg.inv(M0) @ M))
            c = comps[ci]
            pseudo.append({"kind": "static", "name": I.get("name", ""), "matrix0": M0, "matrix": M.copy(),
                           "parts": [{"pos0": (P[c["rows"]] - c["origin"]).astype(np.float32), "idx": c["faces"]}]})
            counts["static"] += 1
    # ---- props, per model: the scene's copies paired with the level's - standing still, by name, by distance -
    # and the copies left over are new (placed from the library). Names alone are not enough: a level written by an
    # earlier export may number its props differently.
    ref_re = re.compile(r"levels/" + re.escape(name) + r"/mu/" + re.escape(name) + r"_mu_(\d+)$", re.I)
    new_props, removed_props = [], []
    scene_by_model, comp_by_model = {}, {}
    for k, J in enumerate(instances):
        comp_by_model.setdefault(J.get("model"), []).append(k)
    for I in scene:
        if I.get("kind") != "sdk" or I.get("marker"):
            continue
        m = ref_re.search((I.get("visual") or "").replace("\\", "/"))
        if m is not None:                    # a model the scene had - deleted copies count as not there
            lst = scene_by_model.setdefault(int(m.group(1)), [])
            if not I.get("deleted"):
                lst.append(I)
    for mid, S in scene_by_model.items():
        C = list(comp_by_model.get(mid, []))
        if not C:
            continue
        left = []
        for I in S:                                     # standing where the level has a copy
            M = np.asarray(I["matrix"], np.float64)
            hit = next((k for k in C if np.allclose(instances[k]["matrix0"], M, atol=1e-3)), None)
            if hit is None:
                left.append(I)
            else:
                C.remove(hit)
        rest = []
        for I in left:                                  # moved: by the number in its name, if that copy is free
            nm = re.fullmatch(re.escape(name) + r"_mu_" + str(mid) + r"_(\d+)", I.get("name", ""), re.I)
            k = int(nm.group(1)) if nm else -1
            if k in C and not I.get("placed"):
                C.remove(k)
                instances[k]["matrix"] = np.asarray(I["matrix"], np.float64).copy()
                edited.add(k)
                counts["props"] += 1
            else:
                rest.append(I)
        for I in rest:                                  # else the nearest free copy, else a new one
            M = np.asarray(I["matrix"], np.float64)
            if C:
                k = min(C, key=lambda c: float(np.linalg.norm(instances[c]["matrix0"][3, :3] - M[3, :3])))
                C.remove(k)
                instances[k]["matrix"] = M.copy()
                edited.add(k)
                counts["props"] += 1
            else:
                new_props.append((comp_by_model[mid][0], M.copy()))
        removed_props.extend(C)                         # copies the scene no longer has (deleted there)
    counts["new_props"] = len(new_props)
    counts["removed_props"] = len(removed_props)
    # ---- spawn objects moved in the scene (by name)
    sp = read(level_dir + "level.spawn")
    by_name = {}
    for o in spawn.level_spawn(sp) if sp else []:
        by_name.setdefault(o["name"], []).append(o)
    if not sp:                                       # CS / CoP: no level.spawn - the objects of all.spawn by name,
        sp = read("spawns/all.spawn") or b""         # the one where the scene had it (names repeat across levels)
        want = {I.get("name"): I for I in scene if I.get("marker") == "spawn" and not I.get("placed")}
        for o in spawn.all_spawn(sp) if sp else []:
            I = want.get(o["name"])
            if I is None:
                continue
            p0 = np.asarray(I.get("matrix0", I["matrix"]), np.float64)[3, :3]
            if float(np.max(np.abs(np.asarray(o["pos"], np.float64) - p0))) < 0.01:
                by_name.setdefault(o["name"], []).append(o)
    from .glview import compose
    from ..core import spawner as spawner_mod
    for I in scene:
        if I.get("marker") != "spawn" or I.get("placed"):
            continue
        objs = by_name.get(I.get("name"))
        if not objs or len(objs) != 1:
            continue
        o = objs[0]
        a = o["angle"]
        M0 = compose(np.array(o["pos"], np.float64), (a[1], a[0], a[2]), np.ones(3))
        M = np.asarray(I["matrix"], np.float64)
        zedit = None
        if I.get("zone") and I.get("shapes"):     # type, size, power, count: against the game's own packet
            from ..core import zones as _zones
            zedit = _zones.scene_edit(I, sp, o)
        sedit = spawner_mod.scene_spawn_edit(I, sp, o) if I.get("spawndata") else I.get("spawn_edit")
        if np.allclose(M0[3, :3], M[3, :3], atol=1e-3) and (not I.get("rot_key") or np.allclose(M0[:3, :3], M[:3, :3], atol=1e-4)) \
                and not zedit and not sedit:
            continue
        if not I.get("rot_key"):          # a box (no model): only its place changed
            M = M0.copy()
            M[3, :3] = np.asarray(I["matrix"])[3, :3]
        k = len(instances)
        instances.append({"kind": "spawn", "obj": o, "name": o["name"], "section": o["section"], "matrix": M,
                          "matrix0": M0, "parts": [], "zone_edit": zedit, "shapes": I.get("shapes"),
                          "spawn_edit": sedit})
        edited.add(k)
        counts["spawn"] += 1
    # ways of the scene (way.part, made or changed here) against the game's patrol paths: the changed and new ones
    # written again (AI node and graph point under a point that is not where the game had it), emptied ones dropped
    new_ways = []
    counts["new_ways"] = 0
    patrols = {"set": [], "drop": []}
    from ..core import sdk_scene as _ss
    ways_ = _ss.scene_ways(scene)
    if ways_:
        from ..core import decompile_parts as _dp, spawner as _sp
        alls = read("spawns/all.spawn") or b""
        base_paths = {p_["name"]: p_ for p_ in _dp.patrol_paths(alls)} if alls else {}
        ai_ct = None
        for w in ways_:
            name = w["path"]["name"]
            bp = base_paths.get(name)
            spts, sedges = w["path"]["points"], w["path"]["edges"]
            if not spts:
                if bp is not None:
                    patrols["drop"].append(name)
                continue
            if bp is not None:
                bidx = {v: i for i, v in enumerate(bp.get("ids") or range(len(bp["points"])))}
                bedges = {(bidx[a], bidx[b]) for a, b, _w in bp.get("edges", ()) if a in bidx and b in bidx}
                same = len(bp["points"]) == len(spts) and all(
                    pn == bpt[0] and fl == bpt[2] and np.abs(np.asarray(pos) - np.asarray(bpt[1])).max() < 1e-3
                    for (pn, pos, fl), bpt in zip(spts, bp["points"])) and bedges == {(a, b) for a, b, _w in sedges}
                if same:
                    continue
            if ai_ct is None:
                try:
                    ai_ct = _sp._ai_and_cross(read, level_dir)
                except Exception:  # noqa: BLE001
                    ai_ct = (None, None)
            ai_, ct_ = ai_ct
            old = {}
            for bpt in (bp["points"] if bp is not None else []):
                old[(bpt[0], tuple(np.round(np.asarray(bpt[1], np.float64), 2)))] = (bpt[3], bpt[4])
            pts = []
            for pn, pos, fl in spts:
                hit = old.get((pn, tuple(np.round(np.asarray(pos, np.float64), 2))))
                if hit is None:
                    node, gv = 0xFFFFFFFF, 0xFFFF
                    if ai_ is not None:
                        p32 = np.asarray(pos, np.float32)
                        n_ = ai_.vertex_id(p32)
                        n_ = n_ if n_ >= 0 else ai_.nearest_vertex(p32)
                        if n_ >= 0:
                            node = n_
                            if ct_ is not None and n_ < len(ct_.cells):
                                gv = int(ct_.cells["g"][n_])
                    hit = (node, gv)
                pts.append((pn, pos, fl, hit[0], hit[1]))
            patrols["set"].append({"name": name, "points": pts, "ids": list(range(len(pts))), "edges": sedges})
    counts["patrols"] = len(patrols["set"]) + len(patrols["drop"])
    spawn_removed = sorted({I["name"] for I in scene if I.get("marker") == "spawn" and I.get("deleted")
                            and not I.get("placed") and I.get("name") in by_name})
    counts["spawn_removed"] = len(spawn_removed)
    # ---- writing the geometry, collision, light, sectors and AI
    edit = level_edit.LevelEdit(read, level_dir, instances + pseudo)
    report = {}
    if reordered:
        edit.out[level_dir + "level"] = lv
        notes.append(tr("ge.reordered", n=reordered))
    if moves:
        step(3, 7, tr("ge.geometry"))
        lv2, geom2, geomx2 = se.apply(lv, geom, geomx, comps, rows, P, moves)
        edit.out[level_dir + "level"] = lv2
        edit.out[level_dir + "level.geom"] = geom2
        if geomx2 is not None:
            edit.out[level_dir + "level.geomx"] = geomx2
    if moves or counts["props"]:
        step(4, 7, tr("ge.collision"))
        try:
            edit.collision()
        except Exception as e:  # noqa: BLE001
            notes.append(tr("ge.ai_failed", e=e))
    live = [mi for mi in range(len(moves)) if mi not in set(removed_statics)]
    if live and edit.cf is not None:
        from ..core import cform, relight
        moves, pseudo = [moves[mi] for mi in live], [pseudo[mi] for mi in live]
        step(5, 7, tr("ge.light"))
        mesh_old = edit.mesh_before_ai or edit.mesh
        try:
            scale = relight.level_scale(mesh_old, instances, parsed["sun"]) if parsed.get("sun") is not None else None
            geom3, lmaps, rep = se.relight(lv2, geom, geom2, comps, rows, P, moves, mesh_old, edit.mesh, parsed.get("sun"),
                                           read, level_dir, scale)
            edit.out[level_dir + "level.geom"] = geom3
            edit.out.update(lmaps)
            report["light"] = rep
        except Exception as e:  # noqa: BLE001 - the geometry still goes; its light stays as it was
            notes.append(tr("ge.light_failed", e=e))
        step(6, 7, tr("ge.sectors"))
        try:
            ver, v, f, stride = edit.cf
            changes = se.sector_moves(lv2, comps, rows, moves, edit.mesh, [I.get("cf_faces", []) for I in pseudo],
                                      f[:, 3] >> 16)
            if changes:
                for mi, new, _old in changes:
                    ids = np.asarray(pseudo[mi].get("cf_faces", []), np.int64)
                    if len(ids):
                        f[ids, 3] = (f[ids, 3] & 0xFFFF) | (np.uint32(new) << np.uint32(16))
                edit.cf = (ver, v, f, stride)
                edit.out[level_dir + "level.cform"] = cform.write(ver, v, f)
                lv3, geom4, rep = se.reassign(edit.out[level_dir + "level"], edit.out[level_dir + "level.geom"],
                                              comps, rows, moves, changes)
                edit.out[level_dir + "level"] = lv3
                edit.out[level_dir + "level.geom"] = geom4
                report["sectors"] = rep
        except Exception as e:  # noqa: BLE001
            notes.append(tr("ge.sectors_failed", e=e))
    if removed_statics and edit.cf is not None:     # the shrunk pieces' collision faces out of level.cform
        from ..core import cform, raycast
        ver, v, f, stride = edit.cf
        a_ = v[f[:, 1]] - v[f[:, 0]]
        b_ = v[f[:, 2]] - v[f[:, 0]]
        keep = np.linalg.norm(np.cross(a_, b_), axis=1) > 1e-7
        if not keep.all():
            f = f[keep]
            edit.cf = (ver, v, f, stride)
            edit.mesh = raycast.Mesh(v, f[:, :3])
            edit.out[level_dir + "level.cform"] = cform.write(ver, v, f)
        notes.append(tr("ge.static_removed", n=len(removed_statics)))
    # moved props written now, while the visuals still have the numbers the parse gave them (new copies come next
    # and are put in among them)
    props_moved = sorted(k for k in edited if instances[k].get("kind") == "prop")
    if props_moved:
        from ..core import level_export
        edit.out[level_dir + "level"] = level_export.export(edit.out.get(level_dir + "level", lv), instances,
                                                            set(props_moved))
        for k in props_moved:
            instances[k]["saved"] = instances[k].get("saved", []) + [instances[k]["matrix"].copy()]
            instances[k]["matrix0"] = instances[k]["matrix"].copy()
        edited -= set(props_moved)
    if removed_props:
        try:
            _remove_props(edit, level_dir, lv, instances, removed_props)
            notes.append(tr("ge.removed_props", n=len(removed_props)))
        except Exception as e:  # noqa: BLE001
            notes.append(tr("ge.props_failed", e=e))
    if new_props:
        step(6, 7, tr("ge.new_props"))
        try:
            _add_new_props(edit, level_dir, lv, instances, new_props, parsed.get("sun"))
        except Exception as e:  # noqa: BLE001
            notes.append(tr("ge.props_failed", e=e))
    # grass: the scene's grass strokes on the game's level.details, and the slots over changed terrain given the new
    # ground range
    if terrain and (terrain.get("grass") or terrain.get("areas")):
        det = read(level_dir + "level.details")
        if det:
            from ..core import terrain_edit
            pts = []
            for I in scene:
                if I.get("kind") == "sdk" and not I.get("marker") and "terrain" in str(I.get("visual", "")).lower():
                    M_ = np.asarray(I["matrix"], np.float64)
                    for part in I.get("parts", ()):
                        pts.append(np.asarray(part["pos0"], np.float64) @ M_[:3, :3] + M_[3, :3])
            heights = terrain_edit.ground_heights(np.concatenate(pts)) if pts else None
            try:
                edit.out[level_dir + "level.details"] = terrain_edit.apply_details(
                    det, list(terrain.get("grass") or []) + list(terrain.get("areas") or []), heights)
                notes.append(tr("ge.grass", g=len(terrain.get("grass") or []), t=len(terrain.get("areas") or [])))
            except ValueError as e:
                notes.append(str(e))
    # AI brushes of the scene: boxes where the grid is grown (over new floors, bridges ...) or taken out
    for I in scene:
        if I.get("kind") == "ai_brush" and not I.get("deleted"):
            M_ = np.asarray(I["matrix"], np.float64)
            corners = np.array([[x, y, z, 1.0] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) @ M_
            edit.ai_brushes.append((I.get("mode", "fill"), corners[:, :3].min(0), corners[:, :3].max(0)))
    if edit.ai_brushes:
        counts["ai_brushes"] = len(edit.ai_brushes)
    # graph points added or deleted in the scene (against the game's own graph): the level's part of the game graph
    # is built again
    gps = [I for I in scene if I.get("group") == "graph_point" and I.get("marker") == "spawn" and I.get("kind") == "sdk"]
    if gps:
        try:
            pts_ = graph_points_of(edit, read, level_dir, gps)
        except Exception as e:  # noqa: BLE001
            pts_ = None
            notes.append(tr("ge.graph_failed", e=e))
        if pts_ is not None:
            edit.gp_points = pts_
            counts["graph_points"] = len(pts_)
    if (moves or counts["props"] or new_props or removed_props or edit.ai_brushes) and rebuild_ai:
        try:
            edit.ai_grid()
        except Exception as e:  # noqa: BLE001 - the geometry is still exported; the note says what is stale
            notes.append(tr("ge.ai_failed", e=e))
    if edit.gp_points is not None and rebuild_ai and not edit.done.get("graph"):
        try:
            edit.graph()
        except Exception as e:  # noqa: BLE001
            notes.append(tr("ge.graph_failed", e=e))
    if edit.report.get("graph") and "added" in edit.report["graph"]:
        gr_ = edit.report["graph"]
        notes.append(tr("ge.graph_done", n=gr_["points"], a=gr_["added"], r=gr_["removed"]))
    if edit.report.get("ai") and edit.report["ai"].get("cells"):
        r = edit.report["ai"]
        notes.append(tr("ge.ai_done", c=r["cells"], m=r["made"], u=r.get("unchanged", 0)))
    try:
        def pname(k):
            J = instances[k]
            return J.get("name") or f"{name}_mu_{J.get('model')}_{J.get('id', k)}"
        placed = [(pname(k), edit.world_tris(instances[k])) for k in props_moved]
        placed += [(I["name"], edit.world_tris(I)) for I in pseudo]
        placed += [(f"{name}_mu_{instances[k].get('model')} (+)", edit.world_tris(instances[k], M)) for k, M in new_props]
        for obj, paths in path_conflicts(read("spawns/all.spawn"), placed):
            notes.append(tr("ge.on_paths", obj=obj, paths=", ".join(paths)))
    except Exception:  # noqa: BLE001 - only a warning
        pass
    if report.get("light"):
        r = report["light"]
        notes.append(tr("ge.light_done", v=r["vertices"], t=r["texels"], m=r["lightmaps"]))
    if report.get("sectors", {}).get("moved_to_sector"):
        notes.append(tr("ge.sectors_done", n=report["sectors"]["moved_to_sector"]))
    if counts.get("new_props"):
        notes.append(tr("ge.new_props_done", n=counts["new_props"]))
    if level_dir + "level" in edit.out:          # whatever was added: children before parents
        edit.out[level_dir + "level"] = se.fix_order(edit.out[level_dir + "level"])[0]
    if spawn_removed:
        notes.append(tr("ge.spawn_removed", n=len(spawn_removed)))
    return {"instances": instances, "edited": edited, "edit": edit, "counts": counts, "notes": notes,
            "spawn_removed": spawn_removed,
            "new_ways": new_ways,
            "patrols": patrols,
            "statics_seen": len(statics), "statics_matched": len(used),
            "statics_live": len(statics)}


def _add_new_props(edit, level_dir, level0, instances, new_props, sun):
    """New copies of the level's props: their visuals (a copy of a placed one's, with the new matrix and the light
    measured there), their collision (a copy of that one's), the AI grid around them marked for rebuilding."""
    from ..core import cform, raycast, relight, static_export as se
    from ..core.level_edit import AI_MARGIN
    ver, v, f, stride = edit._load_cform()
    mesh = edit.mesh
    scale = relight.level_scale(mesh, instances, sun) if sun is not None else None
    adds = []
    for k, M in new_props:
        tpl = instances[k]
        pos = M[3, :3]
        t, tri = mesh.cast(np.array([pos + [0, 1.0, 0]]), np.array([[0.0, -60.0, 0.0]]), 1.0)
        sector = int(f[int(tri[0]), 3] >> 16) if tri[0] >= 0 else 0
        light = None
        if sun is not None:
            r = relight.relight(mesh, tpl, tpl["matrix0"], M, sun, scale)
            if r is not None:
                light = [r] * len(tpl["parts"])
        own = edit.world_tris(tpl, tpl["matrix0"])
        src = cform.prop_faces(v, f, mesh, own) if len(own) else np.zeros(0, np.int64)
        v, f, _ids = se.copy_collision(v, f, src, tpl["matrix0"], M, sector)
        pts = edit.world_tris(tpl, M).reshape(-1, 3)
        if len(pts):
            edit.ai_rects.append(edit._rect(pts, AI_MARGIN))
        if len(_ids):
            edit.ai_tris.append(v[f[np.asarray(_ids, np.int64), :3]])
        adds.append((tpl, M, sector, light))
    base = edit.out.get(level_dir + "level", level0)
    lv2, _ids = se.add_props(base, adds)
    edit.out[level_dir + "level"] = lv2
    edit.cf = (ver, v, f, stride)
    edit.mesh_before_ai = edit.mesh_before_ai or edit.mesh
    edit.mesh = raycast.Mesh(v, f[:, :3])
    edit.out[level_dir + "level.cform"] = cform.write(ver, v, f)


def _remove_props(edit, level_dir, level0, instances, ids):
    """Copies of props the scene does not have: out of the level's tree, their collision faces deleted."""
    from ..core import cform, raycast, static_export as se
    from ..core.level_edit import AI_MARGIN, FREE_MARGIN
    ver, v, f, stride = edit._load_cform()
    mesh = edit.mesh
    drop = []
    for k in ids:
        I = instances[k]
        own = edit.world_tris(I, I["matrix0"])
        if len(own):
            ids_k = cform.prop_faces(v, f, mesh, own)
            drop.append(ids_k)
            pts = own.reshape(-1, 3)
            edit.ai_rects.append(edit._rect(pts, AI_MARGIN))
            edit.ai_free.append(edit._rect(pts, FREE_MARGIN))
            if len(ids_k):
                gone = v[f[np.asarray(ids_k, np.int64), :3]].copy()
                edit.ai_tris.append(gone)
                edit.free_tris.append(gone)
    vis = [x for k in ids for x in instances[k]["visuals"]]
    edit.out[level_dir + "level"] = se.unlink_visuals(edit.out.get(level_dir + "level", level0), vis)
    if drop:
        keep = np.ones(len(f), bool)
        keep[np.concatenate(drop)] = False
        f = f[keep]
        edit.cf = (ver, v, f, stride)
        edit.mesh_before_ai = edit.mesh_before_ai or edit.mesh
        edit.mesh = raycast.Mesh(v, f[:, :3])
        edit.out[level_dir + "level.cform"] = cform.write(ver, v, f)


def path_conflicts(allspawn, items, margin=0.3):
    """Patrol path points (NPC routes and job places) that stand under the shadow of an object's triangles.
    items: [(name, world triangles)] -> [(name, ["path:point", ...])]"""
    from ..core.decompile_parts import patrol_paths
    if not allspawn or not items:
        return []
    pts = []
    for p in patrol_paths(allspawn):
        pp = p["points"]
        for _vid, (pn, pos, _fl, _node, _gv) in (pp.items() if isinstance(pp, dict) else enumerate(pp)):
            pts.append((p["name"] + ":" + pn.split("|")[0], pos))
    if not pts:
        return []
    P = np.array([q for _n, q in pts], np.float64)
    out = []
    for name, tris in items:
        T = np.asarray(tris, np.float64).reshape(-1, 3, 3)
        if not len(T):
            continue
        lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
        near = np.nonzero((P[:, 0] >= lo[0] - margin) & (P[:, 0] <= hi[0] + margin) & (P[:, 2] >= lo[2] - margin) &
                          (P[:, 2] <= hi[2] + margin) & (P[:, 1] >= lo[1] - 2.0) & (P[:, 1] <= hi[1] + 0.5))[0]
        hit = []
        a, b, c = T[:, 0][:, [0, 2]], T[:, 1][:, [0, 2]], T[:, 2][:, [0, 2]]
        for i in near:
            for dx, dz in ((0, 0), (margin, 0), (-margin, 0), (0, margin), (0, -margin)):
                q = P[i, [0, 2]] + (dx, dz)
                d1 = (b[:, 0] - a[:, 0]) * (q[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[0] - a[:, 0])
                d2 = (c[:, 0] - b[:, 0]) * (q[1] - b[:, 1]) - (c[:, 1] - b[:, 1]) * (q[0] - b[:, 0])
                d3 = (a[:, 0] - c[:, 0]) * (q[1] - c[:, 1]) - (a[:, 1] - c[:, 1]) * (q[0] - c[:, 0])
                inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
                area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
                if (inside & (area > 1e-6)).any():
                    hit.append(pts[i][0])
                    break
        if hit:
            out.append((name, sorted(set(hit))[:6] + (["…"] if len(set(hit)) > 6 else [])))
    return out
