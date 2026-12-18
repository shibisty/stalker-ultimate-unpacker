"""Graph points of one level added, deleted or moved: the level's part of the game graph built again the way xrAI
does it (game_graph_builder.cpp), the rest of the graph kept, and every global graph point number that moved
followed through.

- The level's points stay one block in the graph (xrAI writes them so); points after it shift by the change in count.
- Cross table: each AI node -> the nearest point over the node links (game_graph.build_cross).
- Edges inside the level: two points whose cross-table regions touch (fill_neighbours), the length of the walk
  between them (path_distance: the straight line when it can be walked, else the path over the nodes); then the long
  edge of every triangle is dropped (create_tripples / process_tripple). An edge between two points that were linked
  before keeps the length xrAI gave it.
- Edges to other levels (level changers' points) are kept; one to a deleted point goes to the nearest point left.
- Death points: a kept point keeps its own; a new one gets up to 255 random nodes of its region (xr_graph_merge).
- Old global number -> new: returned, for all.spawn (objects, level changers, patrol points) and the other levels'
  cross tables (inside the graph in CS / CoP, level.gct files in SoC)."""
import struct

import numpy as np

from . import game_graph as gg

DEATH_POINTS = 255


def _neighbours(L, cells_g, start, me):
    """Regions next to graph point me: flood its region from its node (xrAI's fill_neighbours)."""
    seen = {int(start)}
    stack = [int(start)]
    out = []
    while stack:
        n = stack.pop()
        for m in L[n]:
            m = int(m)
            if m < 0 or m in seen:
                continue
            g = int(cells_g[m])
            if g != me:
                if g not in out:
                    out.append(g)
                continue
            seen.add(m)
            stack.append(m)
    return out


def _walk(L, P, a, b):
    """Length of the walk between nodes a and b: the straight line (xz) when the path over the nodes is about as
    long (xrAI: when check_position_in_direction passes), else the path over the node centres."""
    d = float(np.linalg.norm((P[b] - P[a])[[0, 2]]))
    r = gg.path_length(L, P, a, [b], limit=6000.0)
    if b not in r:
        return 6000.0
    return d if r[b] <= d * 1.05 + 0.5 else r[b]


def _optimize(edges, fixed=()):
    """xrAI's optimize_graph: edges {(a, b): w} (both ways listed); triples by the shorter of the two ways,
    longest first; an edge a-b goes when a has another neighbour c that is linked with b."""
    adj = {}
    for (a, b) in edges:
        adj.setdefault(a, set()).add(b)
    trip = []
    for (a, b), w in edges.items():
        if b < a and (b, a) in edges or (a, b) in fixed or (b, a) in fixed:
            continue
        trip.append((min(w, edges.get((b, a), w)), a, b))
    trip.sort(reverse=True)
    for _w, a, b in trip:
        if (a, b) not in edges and (b, a) not in edges:
            continue
        for c in list(adj.get(a, ())):
            if c == b:
                continue
            if c in adj.get(b, ()) or b in adj.get(c, ()):
                edges.pop((a, b), None)
                edges.pop((b, a), None)
                adj.get(a, set()).discard(b)
                adj.get(b, set()).discard(a)
                break
    return edges


def rebuild_level(g, lid, ai, points, seed=0):
    """g: GameGraph (changed in place); lid: the level's id; ai: its LevelAI; points: the level's graph points as the
    scene has them, in order: [{"old": old global number or None, "pos": (3,), "types": 4 bytes or None}].
    -> (old global -> new global or -1 (array), the level's new CrossTable)"""
    lvl = g.level_of()
    vs = np.nonzero(lvl == lid)[0]
    if not len(vs):
        raise gg.GraphError("the level has no graph points")
    s0, n_old = int(vs[0]), len(vs)
    if not np.all(lvl[s0:s0 + n_old] == lid):
        raise gg.GraphError("the level's graph points are not one block")
    lv = next(x for x in g.levels if x["id"] == lid)
    off = np.asarray(lv["offset"], np.float32)
    n_new = len(points)
    if not n_new:
        raise gg.GraphError("a level needs at least one graph point")
    delta = n_new - n_old
    nv0 = len(g.vertices)
    old2new = np.arange(nv0, dtype=np.int64)
    old2new[s0 + n_old:] += delta
    old2new[s0:s0 + n_old] = -1
    for j, p in enumerate(points):
        if p.get("old") is not None:
            old2new[int(p["old"])] = s0 + j
    # nodes of the points
    P = ai.positions()
    L = np.where(ai.links == 0x7FFFFF, -1, ai.links).astype(np.int64)
    L[(L < 0) | (L >= ai.count)] = -1
    nodes = []
    for p in points:
        q = np.asarray(p["pos"], np.float32)
        n = ai.vertex_id(q)
        nodes.append(n if n >= 0 else ai.nearest_vertex(q))
    labels = np.arange(s0, s0 + n_new)
    ct_old = g.cross.get(lid)
    ver = ct_old.version if ct_old is not None else 2
    ct = gg.build_cross(ai.links, ai.cell, nodes, labels, ver, n_new, ai.guid,
                        ct_old.game_guid if ct_old is not None else g.guid)
    cg = ct.cells["g"].astype(np.int64)
    # edges inside the level
    old_w = {}
    vert_edges = {}
    for v in range(nv0):
        for e in g.vertex_edges(v):
            vert_edges.setdefault(v, []).append((int(g.edges["v"][e]), float(g.edges["d"][e])))
    for v in vs:
        for w, d in vert_edges.get(int(v), []):
            if lvl[w] == lid:
                old_w[(int(v), int(w))] = d
    new_of = {int(p["old"]): s0 + j for j, p in enumerate(points) if p.get("old") is not None}
    old_of = {v: k for k, v in new_of.items()}
    moved = {s0 + j for j, p in enumerate(points)
             if p.get("old") is None or np.abs(np.asarray(p["pos"]) - g.vertices["lp"][int(p["old"])]).max() > 1e-3}
    # points whose region changed: new and moved ones and the old neighbours of the moved and deleted ones; edges
    # between two others stay as xrAI made them
    deleted = [int(v) for v in vs if old2new[v] < 0]
    affected = set(moved)
    for v in deleted + [old_of[m] for m in moved if m in old_of]:
        for w, _d in vert_edges.get(v, []):
            if lvl[w] == lid and old2new[w] >= 0:
                affected.add(int(old2new[w]))
    edges, fixed = {}, set()
    for (a0, b0), d in old_w.items():
        a, b = int(old2new[a0]), int(old2new[b0])
        if a >= 0 and b >= 0 and a not in affected and b not in affected:
            edges[(a, b)] = d
            fixed.add((a, b))
    for me in sorted(affected):
        j = me - s0
        for nb in _neighbours(L, cg, nodes[j], me):
            if not s0 <= nb < s0 + n_new:
                continue
            for x, y in ((me, nb), (nb, me)):
                if (x, y) in edges:
                    continue
                a0, b0 = old_of.get(x), old_of.get(y)
                if x not in moved and y not in moved and (a0, b0) in old_w:
                    edges[(x, y)] = old_w[(a0, b0)]
                else:
                    edges[(x, y)] = _walk(L, P, nodes[x - s0], nodes[y - s0])
    edges = _optimize(edges, fixed)
    # edges to other levels: kept (a deleted end goes to the nearest point left on this level)
    lp_new = np.array([np.asarray(p["pos"], np.float32) for p in points])

    def nearest_here(v_old):
        d = ((lp_new - g.vertices["lp"][v_old]) ** 2).sum(1)
        return s0 + int(d.argmin())
    out_edges = {}
    for v in range(nv0):
        a = old2new[v] if old2new[v] >= 0 else (nearest_here(v) if lvl[v] == lid else -1)
        if a < 0:
            continue
        for w, d in vert_edges.get(v, []):
            if lvl[v] == lid and lvl[w] == lid:
                continue                                  # inside the level: built above
            b = old2new[w] if old2new[w] >= 0 else (nearest_here(w) if lvl[w] == lid else -1)
            if b >= 0 and a != b:
                out_edges.setdefault(int(a), []).append((int(b), d))
    for (a, b), d in edges.items():
        out_edges.setdefault(a, []).append((b, d))
    # vertices
    nv1 = nv0 + delta
    V = np.zeros(nv1, gg.VERTEX)
    keep_other = np.nonzero(lvl != lid)[0]
    V[old2new[keep_other]] = g.vertices[keep_other]
    rng = np.random.default_rng(seed)
    region = {}
    for j, p in enumerate(points):
        v = s0 + j
        if p.get("old") is not None:
            V[v] = g.vertices[int(p["old"])]
        else:
            V[v]["types"] = np.frombuffer(bytes(p.get("types") or b"\x00\x00\x00\x00")[:4].ljust(4, b"\x00"), np.uint8)
        V[v]["lp"] = np.asarray(p["pos"], np.float32)
        V[v]["gp"] = np.asarray(p["pos"], np.float32) + off
        V[v]["ln"] = np.uint32(lid) | (np.uint32(nodes[j]) << np.uint32(8))
    # death points: kept ones keep theirs (a moved point gets them again: its region changed)
    deaths = []
    for v in range(nv1):
        if s0 <= v < s0 + n_new:
            j = v - s0
            p = points[j]
            if p.get("old") is not None and v not in moved:
                deaths.append(g.points[g.vertex_points(int(p["old"]))])
                continue
            if v not in region:
                region[v] = np.nonzero(cg == v)[0]
            ids = region[v]
            if len(ids) > DEATH_POINTS:
                ids = rng.choice(ids, DEATH_POINTS, replace=False)
            dp_ = np.zeros(len(ids), gg.POINT)
            dp_["p"] = P[ids]
            dp_["node"] = ids
            dp_["d"] = ct.cells["d"][ids]
            deaths.append(dp_)
        else:
            vo = int(np.nonzero(old2new == v)[0][0])
            deaths.append(g.points[g.vertex_points(vo)])
    E, D = [], []
    base_e = nv1 * gg.VERTEX.itemsize
    ne = sum(len(out_edges.get(v, ())) for v in range(nv1))
    base_p = base_e + ne * gg.EDGE.itemsize
    eo, po = base_e, base_p
    for v in range(nv1):
        lst = out_edges.get(v, [])
        V[v]["eo"], V[v]["nc"] = eo, len(lst)
        for b, d in lst:
            E.append((b, d))
        eo += len(lst) * gg.EDGE.itemsize
        V[v]["po"], V[v]["dc"] = po, min(len(deaths[v]), 255)
        D.append(deaths[v][:255])
        po += min(len(deaths[v]), 255) * gg.POINT.itemsize
    g.vertices = V
    g.edges = np.array(E, gg.EDGE) if E else np.zeros(0, gg.EDGE)
    g.points = np.concatenate(D) if D else np.zeros(0, gg.POINT)
    g.head = struct.pack("<BHII", g.version, nv1, len(g.edges), len(g.points)) + g.head[11:]
    # cross tables: this level's new one; the others' numbers follow
    for l2, c2 in list(g.cross.items()):
        if l2 == lid:
            g.cross[l2] = ct
        else:
            c2.cells["g"] = remap_ids(c2.cells["g"], old2new)
    return old2new, ct


def remap_ids(ids, old2new):
    ids = np.asarray(ids).astype(np.int64)
    ok = (ids >= 0) & (ids < len(old2new))
    out = ids.copy()
    out[ok] = np.where(old2new[ids[ok]] >= 0, old2new[ids[ok]], ids[ok])
    return out.astype(np.uint16)


def remap_all_spawn(data, old2new, lid, level_of_new, ct, ai):
    """all.spawn's global graph point numbers followed: every object's graph point (an object of the level standing on
    a node: the point the new cross table gives it, with its distance), level changers' destinations, patrol points.
    -> bytes"""
    from . import spawn, spawn_schema as ss
    buf = bytearray(data)
    for obj in spawn.all_spawn(data):
        r = spawn.state_refs(data, obj)
        if r is not None:
            gv = struct.unpack_from("<H", buf, r["graph"])[0]
            n = struct.unpack_from("<I", buf, r["node"])[0]
            new = int(old2new[gv]) if gv < len(old2new) else gv
            if gv < len(old2new) and (new < 0 or level_of_new[new] == lid) and n < len(ct.cells):
                struct.pack_into("<H", buf, r["graph"], int(ct.cells["g"][n]))
                struct.pack_into("<f", buf, r["distance"], float(ct.cells["d"][n]))
            elif new >= 0:
                struct.pack_into("<H", buf, r["graph"], new)
        if obj["section"] == "level_changer" or "level_changer" in obj["section"]:
            try:
                _c, _v, _sh, ex = ss.classify(data, obj["start"], obj["end"], obj["section"])
            except Exception:  # noqa: BLE001
                ex = {}
            at = ex.get("next_graph_at")
            if at is not None:
                gv = struct.unpack_from("<H", buf, at)[0]
                if gv < len(old2new):
                    new = int(old2new[gv])
                    if new < 0:
                        nn = struct.unpack_from("<I", buf, ex["next_node_at"])[0]
                        new = int(ct.cells["g"][nn]) if nn < len(ct.cells) else gv
                    struct.pack_into("<H", buf, at, new)
    for node_ofs, gv_ofs, _pos in spawn.patrol_points(data):
        gv = struct.unpack_from("<H", buf, gv_ofs)[0]
        n = struct.unpack_from("<I", buf, node_ofs)[0]
        if gv < len(old2new):
            new = int(old2new[gv])
            if (new < 0 or level_of_new[new] == lid) and n < len(ct.cells):
                new = int(ct.cells["g"][n])
            if new >= 0:
                struct.pack_into("<H", buf, gv_ofs, new)
    return bytes(buf)
