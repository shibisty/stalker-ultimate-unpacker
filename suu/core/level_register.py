"""A new level in the game: its graph points, cross table and death points added to the game graph, so that the game
loads it and `jump_to_level <name>` takes the actor there.

Where the graph lives: CoP - spawns/all.spawn chunk 4 (cross tables inside); CS - game.graph v9 (cross tables
inside); SoC - game.graph v8 plus levels/<name>/level.gct, and config/game_levels.ltx lists the levels.
Graph points are spread over the AI grid by farthest-point sampling over node links (about one per SPACING metres
of walking), the first at the actor's start (jump_to_level puts the actor at the level's first vertex). Two points
are linked where their areas of the cross table touch; death points are nodes of a point's area."""
import struct

import numpy as np

from . import game_graph as gg
from .level_edit import _chunks, _replace_chunk

SPACING = 35.0
MAX_POINTS = 64
MIN_PART = 150            # nodes: smaller parts the start does not reach get no graph point
DEATH_POINTS = 16


class RegisterError(ValueError):
    pass


def _bfs(L, sources):
    """steps from the nearest source over links (-1: not reached)"""
    N = len(L)
    steps = np.full(N, -1, np.int64)
    front = np.unique(np.asarray(sources, np.int64))
    steps[front] = 0
    d = 0
    while len(front):
        nb = L[front].ravel()
        nb = nb[nb >= 0]
        nb = np.unique(nb[steps[nb] < 0])
        if not len(nb):
            break
        d += 1
        steps[nb] = d
        front = nb
    return steps


def pick_points(ai, start, spacing=SPACING, max_points=MAX_POINTS):
    """-> node ids of the level's graph points, the first the node at start"""
    L = np.where(ai.links == 0x7FFFFF, -1, ai.links).astype(np.int64)
    s = ai.vertex_id(np.asarray(start, np.float32)) if start is not None else -1
    if s < 0:
        s = ai.nearest_vertex(np.asarray(start, np.float32), 50.0) if start is not None else -1
    if s < 0:
        s = 0
    pts = [s]
    steps = _bfs(L, pts)
    lim = spacing / ai.cell
    while len(pts) < max_points:
        far = int(np.argmax(steps))
        if steps[far] >= lim:
            pts.append(far)
        else:
            un = np.nonzero(steps < 0)[0]
            if len(un) < MIN_PART:
                break
            part = _bfs(L, [un[0]])
            if (part >= 0).sum() < MIN_PART:          # a small island: count it as reached and go on
                steps[part >= 0] = 0
                continue
            pts.append(int(un[0]))
        new = _bfs(L, [pts[-1]])
        steps = np.where(steps < 0, new, np.where(new < 0, steps, np.minimum(steps, new)))
    return pts


def _graph_source(read):
    a = read("spawns/all.spawn")
    if a is not None:
        top = {c: (o, s) for c, o, s in _chunks(a)}
        if 4 in top:
            o, s = top[4]
            return "allspawn", gg.GameGraph(a[o:o + s]), a
    g = read("game.graph")
    if g is None:
        raise RegisterError("the game graph is not found (spawns/all.spawn chunk 4 or game.graph)")
    return "graph", gg.GameGraph(g), a


def _head(g):
    out = [struct.pack("<BHII", g.version, len(g.vertices), len(g.edges), len(g.points)), g.guid, bytes([len(g.levels)])]
    for lv in g.levels:
        out += [lv["name"].encode("cp1251") + b"\0", struct.pack("<3f", *lv["offset"]), bytes([lv["id"]]),
                lv["section"].encode("cp1251") + b"\0", lv["guid"]]
    return b"".join(out)


def register(read, name, ai, start, game="soc", progress=None, changers=False):
    """read(path in gamedata) -> the game's current file; ai: the level's LevelAI (its guid is the level's);
    start: the actor's point. -> ({path in gamedata: bytes}, report). A level of that name already in the graph is
    replaced (its vertices, edges and death points dropped first). changers: a level changer beside the actor's start
    leading there and one back (the retail games have no jump_to_level)."""
    kind, g, allspawn = _graph_source(read)
    old = g.level(name)
    if old is not None:
        g = _drop_level(g, old["id"])
    used = {lv["id"] for lv in g.levels}
    lid = old["id"] if old is not None else next(i for i in range(200, 256) if i not in used)
    offset = (20000.0 + 1000.0 * (lid - 200), 1000.0, 20000.0)
    section = f"level{lid}"
    pts = pick_points(ai, start)
    P = ai.positions().astype(np.float64)
    L = np.where(ai.links == 0x7FFFFF, -1, ai.links).astype(np.int64)
    nv0, ne0, nd0 = len(g.vertices), len(g.edges), len(g.points)
    labels = np.arange(nv0, nv0 + len(pts))
    # the cross table: version and game guid as the game's own
    if g.cross:
        ct0 = next(iter(g.cross.values()))
    else:
        gct = None
        for lv in g.levels:
            gct = read(f"levels/{lv['name']}/level.gct")
            if gct:
                break
        ct0 = gg.CrossTable.parse_gct(gct) if gct else gg.CrossTable(8, 0, 0, b"\0" * 16, g.guid, np.zeros(0, gg.CELL))
    ct = gg.build_cross(ai.links, ai.cell, pts, labels, ct0.version, len(pts), ai.guid, g.guid)
    lab = ct.cells["g"].astype(np.int64)
    # edges: areas that touch over a link
    a = np.repeat(np.arange(len(L)), 4)
    b = L.ravel()
    ok = b >= 0
    a, b = a[ok], b[ok]
    cross = lab[a] != lab[b]
    pairs = np.unique(np.stack([lab[a[cross]], lab[b[cross]]], 1), axis=0) if cross.any() else np.zeros((0, 2), np.int64)
    rng = np.random.default_rng(1)
    V = np.zeros(len(pts), gg.VERTEX)
    E, D = [], []
    types = np.array([0, 0, 0, 0], np.uint8)
    if nv0:
        tv, tc = np.unique(g.vertices["types"], axis=0, return_counts=True)
        types = tv[tc.argmax()]
    for k, node in enumerate(pts):
        gid = int(labels[k])
        V["lp"][k] = P[node]
        V["gp"][k] = P[node] + offset
        V["ln"][k] = np.uint32(lid) | (np.uint32(node) << np.uint32(8))
        V["types"][k] = types
        nb = pairs[pairs[:, 0] == gid, 1]
        V["nc"][k] = min(len(nb), 255)
        V["eo"][k] = len(E)                      # made absolute below
        for w in nb[:255]:
            E.append((int(w), float(np.linalg.norm(P[pts[int(w) - nv0]] - P[node]) * 1.2)))
        mine = np.nonzero(lab == gid)[0]
        pick = rng.choice(mine, min(DEATH_POINTS, len(mine)), replace=False) if len(mine) else np.array([node])
        V["dc"][k] = len(pick)
        V["po"][k] = len(D)
        for n in pick:
            D.append((P[n], int(n), float(ct.cells["d"][n])))
    ne, nd = len(E), len(D)
    nv = nv0 + len(pts)
    g.vertices["eo"] += np.uint32(len(pts) * gg.VERTEX.itemsize)
    g.vertices["po"] += np.uint32(len(pts) * gg.VERTEX.itemsize + ne * gg.EDGE.itemsize)
    V["eo"] = nv * gg.VERTEX.itemsize + (ne0 + V["eo"].astype(np.int64)) * gg.EDGE.itemsize
    V["po"] = nv * gg.VERTEX.itemsize + (ne0 + ne) * gg.EDGE.itemsize + (nd0 + V["po"].astype(np.int64)) * gg.POINT.itemsize
    e = np.zeros(ne, gg.EDGE)
    if ne:
        e["v"] = [x[0] for x in E]
        e["d"] = [x[1] for x in E]
    d = np.zeros(nd, gg.POINT)
    if nd:
        d["p"] = [x[0] for x in D]
        d["node"] = [x[1] for x in D]
        d["d"] = [x[2] for x in D]
    g.vertices = np.concatenate([g.vertices, V])
    g.edges = np.concatenate([g.edges, e])
    g.points = np.concatenate([g.points, d])
    g.levels.append({"name": name, "offset": offset, "id": lid, "section": section, "guid": ai.guid})
    if g.cross:
        g.cross[lid] = ct
    g.head = _head(g)
    if nv > 65535:
        raise RegisterError("the game graph would have more than 65535 vertices")
    out = {}
    if kind == "allspawn":
        allspawn = _replace_chunk(allspawn, 4, g.to_bytes())
    else:
        out["game.graph"] = g.to_bytes()
        if not g.cross:
            out[f"levels/{name}/level.gct"] = ct.to_gct()
    lc = None
    if allspawn is not None and changers:
        try:
            new, lc = add_changers(allspawn, g, lid, name, ai, ct, pts, read)
        except (ValueError, KeyError, IndexError, StopIteration, struct.error) as e:
            new, lc = None, f"level changers: {e}"
        if new is not None:
            allspawn = new
    elif allspawn is not None:            # level changers of an earlier export (the way in is a ticket now): out
        from .spawner import remove_all_spawn
        cleaned, gone = remove_all_spawn(allspawn, [LC_TO.format(name), LC_FROM.format(name)])
        if gone:
            allspawn, lc = cleaned, f"removed {gone} level changers of an earlier export"
            if kind != "allspawn":
                out["spawns/all.spawn"] = allspawn
    if kind == "allspawn" or (allspawn is not None and isinstance(lc, dict)):
        out["spawns/all.spawn"] = allspawn
    gl = read("config/game_levels.ltx")
    if game == "soc" and gl is not None:
        out["config/game_levels.ltx"] = game_levels_ltx(gl, section, name, offset, lid)
    report = {"level_id": lid, "graph_points": len(pts), "edges": ne, "death_points": nd, "vertices": nv,
              "start_node": int(pts[0]), "reached": int((ct.cells["d"] < 1e9).sum()), "nodes": ai.count,
              "changers": lc, "first_vertex": int(nv0), "start_pos": [float(v) for v in P[pts[0]]], "_ct": ct,
              "_graph_pos": {int(labels[k]): P[n].tolist() for k, n in enumerate(pts)}}
    return out, report


def _drop_level(g, lid):
    """the graph without one level's vertices (they are the last ones when we added them; else ids are remapped)"""
    keep = g.level_of() != lid
    if keep.all():
        g.levels = [lv for lv in g.levels if lv["id"] != lid]
        g.cross.pop(lid, None)
        g.head = _head(g)
        return g
    new = np.full(len(keep), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))
    V, E, D = [], [], []
    for v in np.nonzero(keep)[0]:
        x = g.vertices[v].copy()
        es = [g.edges[i] for i in g.vertex_edges(v) if new[int(g.edges["v"][i])] >= 0]
        x["eo"], x["nc"] = len(E), len(es)
        for ed in es:
            ed = ed.copy()
            ed["v"] = new[int(ed["v"])]
            E.append(ed)
        ps = g.vertex_points(v)
        x["po"], x["dc"] = len(D), len(ps)
        D += [g.points[i] for i in ps]
        V.append(x)
    V = np.array(V, gg.VERTEX)
    E = np.array(E, gg.EDGE) if E else np.zeros(0, gg.EDGE)
    D = np.array(D, gg.POINT) if D else np.zeros(0, gg.POINT)
    V["eo"] = len(V) * gg.VERTEX.itemsize + V["eo"].astype(np.int64) * gg.EDGE.itemsize
    V["po"] = len(V) * gg.VERTEX.itemsize + len(E) * gg.EDGE.itemsize + V["po"].astype(np.int64) * gg.POINT.itemsize
    g.vertices, g.edges, g.points = V, E, D
    g.levels = [lv for lv in g.levels if lv["id"] != lid]
    g.cross.pop(lid, None)
    for c in g.cross.values():                  # cross tables name graph vertices by global number
        c.cells["g"] = np.clip(new[np.clip(c.cells["g"].astype(np.int64), 0, len(new) - 1)], 0, None).astype(np.uint16)
    g.head = _head(g)
    return g


def game_levels_ltx(data, section, name, offset, lid):
    """SoC config/game_levels.ltx with the level listed in [levels] and its section (replaced if there)"""
    text = data.decode("cp1251", "replace").replace("\r\n", "\n")
    lines = text.split("\n")
    out, skip, in_levels, listed = [], False, False, False
    for ln in lines:
        s = ln.strip()
        if s.startswith("["):
            if in_levels and not listed:
                out.append(f"\t{section}")
                listed = True
            in_levels = s.lower().startswith("[levels]")
            skip = s.lower() == f"[{section}]"
            if skip:
                continue
        elif skip:
            continue
        if in_levels and s.split(";")[0].strip() == section:
            listed = True
        out.append(ln)
    if in_levels and not listed:
        out.append(f"\t{section}")
    out += ["", f"[{section}]", f" name   = {name}", f' caption = "{name}"',
            f" offset  = {offset[0]:.1f},\t{offset[1]:.1f},\t{offset[2]:.1f}", f" id   = {lid}", ""]
    return "\r\n".join(out).encode("cp1251")


def level_ltx(lo, hi, texture="ui\\ui_map_escape"):
    """levels/<name>/level.ltx: the level map's bounds (the game's PDA reads it)"""
    return ("; level script file\r\n\r\n[level_map]\r\n"
            f"        texture = {texture}\r\n        x1 = {lo[0]:.1f}\r\n        x2 = {hi[0]:.1f}\r\n"
            f"        z1 = {lo[2]:.1f}\r\n        z2 = {hi[2]:.1f}\r\n").encode("cp1251")


# ---- level changers: the retail games have no jump_to_level (a debug build's command), so the way in is a level
# changer near the actor's start (and one back next to the new level's start)
LC_TO, LC_FROM = "suu_lc_to_{}", "suu_lc_from_{}"
LC_SIZE = (1.5, 2.5, 1.5)          # the box's half sizes (m)
LC_AWAY = 6.0                      # how far from the start it stands (m): not on top of the actor


def _node_near(ai, pos, dist=LC_AWAY):
    """a node about `dist` metres from pos (the walkable one closest to that distance), else the nearest one"""
    P = ai.positions().astype(np.float64)
    d = np.linalg.norm(P - np.asarray(pos, np.float64), axis=1)
    ok = np.abs(P[:, 1] - pos[1]) < 1.5
    if ok.any():
        k = np.nonzero(ok)[0]
        return int(k[np.argmin(np.abs(d[k] - dist))])
    return int(np.argmin(d))


def _changer(buf, tpl, name, pos, refs, dest_vertex, dest_node, dest_pos, dest_level, dest_point, spawn_id):
    """a level changer packet from a template one: placed at pos (a box), leading to dest_* -> (packet, update)"""
    from . import spawn, spawn_schema as ss
    from .spawner import make_packet
    pk, upd = make_packet(buf, tpl, tpl["section"], name, tuple(float(v) for v in pos), (0.0, 0.0, 0.0), spawn_id,
                          refs=refs)
    pk = bytearray(pk)
    obj = spawn.packet(pk, 0, len(pk))
    _c, _v, _sh, ex = ss.classify(bytes(pk), 0, len(pk), obj["section"])
    for rec in ex.get("shapes_at", []):
        if rec["type"] == 1:
            struct.pack_into("<12f", pk, rec["at"], LC_SIZE[0], 0, 0, 0, LC_SIZE[1], 0, 0, 0, LC_SIZE[2], 0, LC_SIZE[1] * 0.5, 0)
        else:
            struct.pack_into("<4f", pk, rec["at"], 0, 1.0, 0, max(LC_SIZE))
    struct.pack_into("<H", pk, ex["next_graph_at"], int(dest_vertex))
    q = ex["next_node_at"]
    struct.pack_into("<I3f", pk, q, int(dest_node), *[float(v) for v in dest_pos])
    q += 16
    ver = spawn.state_refs(bytes(pk), obj)["version"]
    q += 4 if ver <= 53 else 12                          # the direction: as the template has it
    e1 = pk.index(b"\0", q)
    e2 = pk.index(b"\0", e1 + 1)
    tail = pk[e2 + 1:]
    new = bytearray(pk[:q]) + dest_level.encode("cp1251") + b"\0" + dest_point.encode("cp1251") + b"\0" + tail
    st = spawn.state_refs(bytes(pk), obj)["graph"]       # the state's size (u16) stands just before it
    struct.pack_into("<H", new, st - 2, len(new) - st + 2)
    return bytes(new), upd


def add_changers(allspawn, g, lid, name, ai, ct, pts, read):
    """all.spawn with a level changer next to the actor's start (to the new level's first graph point) and one back
    on the new level; earlier ones of this level are removed first. g: the game graph with the level in it;
    ct: its cross table; pts: its graph points' nodes. -> (all.spawn bytes, report) or (None, reason)"""
    from . import ai_map, spawn
    from .spawner import all_spawn_next_id, append_all_spawn, remove_all_spawn
    allspawn, _gone = remove_all_spawn(allspawn, [LC_TO.format(name), LC_FROM.format(name)])
    objs = spawn.all_spawn(allspawn)
    actor = next((o for o in objs if o["section"] == "actor"), None)
    tpl = next((o for o in objs if o["section"] == "level_changer"), None)
    if actor is None or tpl is None:
        return None, "no actor or level changer in all.spawn"
    ar = spawn.state_refs(allspawn, actor)
    a_gv = struct.unpack_from("<H", allspawn, ar["graph"])[0]
    a_node = struct.unpack_from("<I", allspawn, ar["node"])[0]
    lvl_of = g.level_of()
    a_lid = int(lvl_of[a_gv])
    a_level = next(lv for lv in g.levels if lv["id"] == a_lid)
    a_ai_data = read(f"levels/{a_level['name']}/level.ai")
    if a_ai_data is None:
        return None, f"levels/{a_level['name']}/level.ai not found"
    a_ai = ai_map.LevelAI(a_ai_data)
    if a_lid in g.cross:
        a_ct = g.cross[a_lid]
    else:
        gct = read(f"levels/{a_level['name']}/level.gct")
        if gct is None:
            return None, f"levels/{a_level['name']}/level.gct not found"
        from .game_graph import CrossTable
        a_ct = CrossTable.parse_gct(gct)
    # on the actor's level, beside the start
    n1 = _node_near(a_ai, actor["pos"])
    p1 = a_ai.positions()[n1]
    refs1 = (int(a_ct.cells["g"][n1]), float(a_ct.cells["d"][n1]), n1)
    first = int(np.nonzero(lvl_of == lid)[0][0])
    P = ai.positions()
    sid = all_spawn_next_id(allspawn)
    to = _changer(allspawn, tpl, LC_TO.format(name), p1, refs1, first, pts[0], P[pts[0]], name,
                  f"{name}_start", sid)
    # on the new level, beside its start, back to the actor's start
    n2 = _node_near(ai, P[pts[0]])
    refs2 = (int(ct.cells["g"][n2]), float(ct.cells["d"][n2]), n2)
    back = _changer(allspawn, tpl, LC_FROM.format(name), P[n2], refs2, a_gv, a_node, actor["pos"], a_level["name"],
                    "start_actor", sid + 1)
    out = append_all_spawn(allspawn, [to, back])
    return out, {"changer_at": [round(float(v), 2) for v in p1], "on_level": a_level["name"],
                 "back_at": [round(float(v), 2) for v in P[n2]]}
