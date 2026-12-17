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


def prepare(read, level_dir, scene, progress=None):
    """read(path from the compiled level's gamedata root); scene: the SDK view's instances.
    -> {"instances", "edited", "edit", "counts", "notes"}  (in a worker thread)"""
    from ..core import level_edit, static_export as se

    def step(i, n, what):
        if progress:
            progress(i, n, what)
    name = level_dir.rstrip("/").split("/")[-1]
    step(0, 5, tr("ge.reading"))
    lv, geom = read(level_dir + "level"), read(level_dir + "level.geom")
    if lv is None or geom is None:
        raise ValueError(level_dir + "level / level.geom: " + tr("exp.missing"))
    geomx = read(level_dir + "level.geomx")
    step(1, 5, tr("ge.cutting"))
    comps, rows, P, parsed = se.components(lv, geom)
    instances = parsed["instances"]                 # the compiled props: kind "prop", matrix0 as in the file
    edited = set()
    counts = {"static": 0, "props": 0, "spawn": 0}
    notes = []
    step(2, 5, tr("ge.matching"))
    # ---- static objects
    mu_re = re.compile(re.escape(name) + r"_mu_\d+_(\d+)$", re.I)
    statics = [I for I in scene if I.get("kind") == "sdk" and not I.get("marker") and not I.get("placed")
               and I.get("parts") and not mu_re.search(I.get("name", ""))
               and not I.get("name", "").lower().endswith("_collision")]     # collision only: no render geometry
    groups = {}
    for I in statics:
        pts = np.concatenate([p["pos0"] for p in I["parts"]])
        tris = sum(len(p["idx"]) for p in I["parts"])
        key = tris
        groups.setdefault(key, []).append((I, pts.min(0), pts.max(0)))
    used = set()
    moves, pseudo = [], []
    for tris, items in groups.items():
        cand = [i for i, c in enumerate(comps) if c["tris"] == tris]
        pending = []
        for I, lo, hi in items:              # unmoved ones first: they take the piece they stand on
            same = [i for i in cand if i not in used and np.allclose(comps[i]["lo"], lo, atol=0.01)
                    and np.allclose(comps[i]["hi"], hi, atol=0.01)]
            M = np.asarray(I["matrix"], np.float64)
            exact = [i for i in same if np.allclose(comps[i]["origin"], M[3, :3], atol=2e-3)
                     and np.allclose(M[:3, :3], np.eye(3), atol=1e-5)]
            if exact:
                used.add(exact[0])
            else:
                pending.append((I, same))
        for I, same in pending:
            free = [i for i in same if i not in used]
            if not free:
                continue
            M = np.asarray(I["matrix"], np.float64)
            ci = min(free, key=lambda i: float(np.linalg.norm(comps[i]["origin"] - M[3, :3])))
            used.add(ci)
            M0 = np.eye(4)
            M0[3, :3] = comps[ci]["origin"]
            moves.append((ci, np.linalg.inv(M0) @ M))
            c = comps[ci]
            pseudo.append({"kind": "static", "name": I.get("name", ""), "matrix0": M0, "matrix": M.copy(),
                           "parts": [{"pos0": (P[c["rows"]] - c["origin"]).astype(np.float32), "idx": c["faces"]}]})
            counts["static"] += 1
    # ---- props
    for I in scene:
        m = mu_re.search(I.get("name", "")) if I.get("kind") == "sdk" and not I.get("marker") else None
        if m is None:
            continue
        k = int(m.group(1))
        if k < len(instances) and not np.allclose(instances[k]["matrix"], I["matrix"], atol=1e-4):
            instances[k]["matrix"] = np.asarray(I["matrix"], np.float64).copy()
            edited.add(k)
            counts["props"] += 1
    # ---- spawn objects moved in the scene (by name)
    sp = read(level_dir + "level.spawn")
    by_name = {}
    for o in spawn.level_spawn(sp) if sp else []:
        by_name.setdefault(o["name"], []).append(o)
    from .glview import compose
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
        if np.allclose(M0[3, :3], M[3, :3], atol=1e-3) and (not I.get("rot_key") or np.allclose(M0[:3, :3], M[:3, :3], atol=1e-4)):
            continue
        if not I.get("rot_key"):          # a box (no model): only its place changed
            M = M0.copy()
            M[3, :3] = np.asarray(I["matrix"])[3, :3]
        k = len(instances)
        instances.append({"kind": "spawn", "obj": o, "name": o["name"], "section": o["section"], "matrix": M,
                          "matrix0": M0, "parts": []})
        edited.add(k)
        counts["spawn"] += 1
    # ---- writing the geometry, collision and AI
    edit = level_edit.LevelEdit(read, level_dir, instances + pseudo)
    if moves:
        step(3, 5, tr("ge.geometry"))
        lv2, geom2, geomx2 = se.apply(lv, geom, geomx, comps, rows, P, moves)
        edit.out[level_dir + "level"] = lv2
        edit.out[level_dir + "level.geom"] = geom2
        if geomx2 is not None:
            edit.out[level_dir + "level.geomx"] = geomx2
    if moves or counts["props"]:
        step(4, 5, tr("ge.collision"))
        try:
            edit.collision()
            edit.ai_grid()
        except Exception as e:  # noqa: BLE001 - the geometry is still exported; the note says what is stale
            notes.append(tr("ge.ai_failed", e=e))
    return {"instances": instances, "edited": edited, "edit": edit, "counts": counts, "notes": notes,
            "statics_seen": len(statics), "statics_matched": len(used)}
