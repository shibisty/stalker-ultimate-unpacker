"""Recomputation of an edited level: collision, AI grid, graph and light, after props and spawn objects moved.

The results stay in memory (`out`: path from the gamedata root -> bytes) until the level is exported:
* collision: the moved props' faces in level.cform go with them;
* AI grid: level.ai rebuilt around the old and new places of moved props (ai_rebuild), every reference to a node
  renumbered (graph points, their death points, the artefact points of all.spawn, spawn objects, patrol paths), the
  covers corrected by the change in openness, then the graph step;
* graph: the cross table of the level rebuilt; moved spawn objects get the node under them and its graph point;
  moved graph_point objects move their graph point (node, edge lengths);
* light: the moved props' light line (c_scale / c_bias) refitted at the new place.
Where the graph lives: CoP - all.spawn chunk 4; CS - game.graph; SoC - game.graph + levels/<name>/level.gct."""
import struct

import numpy as np

from . import spawn_schema, ai_map, ai_rebuild, cform, game_graph, raycast, relight, spawn

AI_MARGIN = 1.5          # metres around a moved prop's box: the area whose covers are corrected
FREE_MARGIN = 1.0        # (old boxes, kept for callers that have no triangles)
CELL_MARGIN = 0.1        # metres around the shadow of changed collision faces: the cells whose nodes are rebuilt
COVER_REACH = 30.0       # covers within this distance of a change are corrected


class EditError(ValueError):
    pass


def _chunks(data):
    return spawn._chunks(data, 0, len(data)) or []


def _replace_chunk(data, cid, payload):
    out, p = [], 0
    for c, o, s in _chunks(data):
        out.append(struct.pack("<II", c, len(payload) if c == cid else s))
        out.append(payload if c == cid else data[o:o + s])
    return b"".join(out)


class LevelEdit:
    def __init__(self, read, level_rel, instances, sun=None):
        """read(path from the gamedata root) -> bytes or None; level_rel: 'levels/<name>/'."""
        self._read = read
        self.dir = level_rel.rstrip("/") + "/"
        self.name = self.dir.rstrip("/").split("/")[-1]
        self.instances, self.sun = instances, sun
        self.out = {}
        self.cf = None           # (version, verts, faces)
        self.mesh = None
        self.ai = None
        self.ai_rects = []       # areas whose AI is stale (collision changed there)
        self.ai_free = []        # old footprints of moved props: nodes may appear there
        self.ai_tris = []        # collision triangles that changed (old and new places): their cells are rebuilt
        self.ai_brushes = []     # AI brushes of the scene: ("fill" / "erase", lo (3), hi (3)) - nodes grown / taken out
        self.free_tris = []      # triangles that left: nodes may appear under them
        self.gp_points = None    # graph points of the level when the scene added or deleted some: [{"old", "pos",
        #                          "types"}] (game_export.graph_points_of) - the level's part of the game graph again
        self.cover_rects = []
        self.mesh_before_ai = None
        self.done = {"collision": False, "ai": False, "graph": False, "light": False}
        self.report = {}

    def read(self, rel):
        return self.out[rel] if rel in self.out else self._read(rel)

    # ---- helpers
    def world_tris(self, I, M=None):
        M = np.asarray(I["matrix"] if M is None else M, np.float64)
        out = []
        for p in I["parts"]:
            if "idx" not in p:
                continue
            loc = p["pos0"][np.asarray(p["idx"], np.int64)].astype(np.float64)
            out.append(loc @ M[:3, :3] + M[3, :3])
        return np.concatenate(out) if out else np.zeros((0, 3, 3))

    def moved_props(self, key):
        """Props whose placement differs from the one the step `key` last used."""
        out = []
        for k, I in enumerate(self.instances):
            if I.get("kind") not in ("prop", "static"):      # static: a piece of a decompiled level's geometry
                continue
            ref = I.get(key, I["matrix0"])
            if not np.allclose(ref, I["matrix"], atol=1e-6):
                out.append(k)
        return out

    def moved_objects(self, key):
        out = []
        for k, I in enumerate(self.instances):
            if I.get("kind") != "spawn":
                continue
            ref = I.get(key, I["matrix0"])
            if not np.allclose(ref, I["matrix"], atol=1e-6):
                out.append(k)
        return out

    def _load_cform(self):
        if self.cf is None:
            data = self.read(self.dir + "level.cform")
            if data is None:
                raise EditError(self.dir + "level.cform: not found")
            self.cf = cform.parse(data)
            self.mesh = raycast.Mesh(self.cf[1], self.cf[2][:, :3])
        return self.cf

    def _load_ai(self):
        if self.ai is None:
            data = self.read(self.dir + "level.ai")
            if data is None:
                raise EditError(self.dir + "level.ai: not found")
            self.ai = ai_map.LevelAI(data)
        return self.ai

    def _graph_source(self):
        """-> (kind, data, path): 'allspawn' (CoP), 'graph' (CS/SoC game.graph)."""
        a = self.read("spawns/all.spawn")
        if a is not None:
            top = {c: (o, s) for c, o, s in _chunks(a)}
            if 4 in top:
                o, s = top[4]
                return "allspawn", game_graph.GameGraph(a[o:o + s]), a
        g = self.read("game.graph")
        if g is None:
            raise EditError("game graph not found (spawns/all.spawn chunk 4 or game.graph)")
        return "graph", game_graph.GameGraph(g), a

    def _save_graph(self, kind, g, allspawn):
        if kind == "allspawn":
            self.out["spawns/all.spawn"] = _replace_chunk(allspawn, 4, g.to_bytes())
        else:
            self.out["game.graph"] = g.to_bytes()
            if allspawn is not None:
                self.out["spawns/all.spawn"] = allspawn

    @staticmethod
    def _rect(pts, grow):
        pts = np.asarray(pts).reshape(-1, 3)
        return (float(pts[:, 0].min() - grow), float(pts[:, 2].min() - grow), float(pts[:, 0].max() + grow),
                float(pts[:, 2].max() + grow))

    # ---- collision
    def collision(self, progress=None):
        ver, v, f = self._load_cform()[:3]
        stride = self.cf[3]
        moved = self.moved_props("cf_matrix")
        boxes = {k: (lambda w: (w.reshape(-1, 3).min(0), w.reshape(-1, 3).max(0)))(self.world_tris(I, I["matrix0"]))
                 for k, I in enumerate(self.instances) if I.get("kind") == "prop"}
        n_faces = 0
        for i, k in enumerate(moved):
            if progress:
                progress(i, len(moved))
            I = self.instances[k]
            m_from = I.get("cf_matrix", I["matrix0"])
            if "cf_faces" not in I:
                own = self.world_tris(I, m_from)
                if not len(own):
                    I["cf_faces"] = np.zeros(0, np.int64)
                else:
                    lo, hi = own.reshape(-1, 3).min(0), own.reshape(-1, 3).max(0)
                    rivals = [self.world_tris(self.instances[j], self.instances[j].get("cf_matrix", self.instances[j]["matrix0"]))
                              for j, (blo, bhi) in boxes.items()
                              if j != k and np.all(blo <= hi + 1) and np.all(bhi >= lo - 1)][:12]
                    I["cf_faces"] = cform.prop_faces(v, f, self.mesh, own, rivals)
            ids = I["cf_faces"]
            if len(ids):
                old_pts = v[np.unique(f[ids, :3])]
                old_tris = v[f[ids, :3]].copy()
                v, f = cform.move(v, f, ids, m_from, I["matrix"])
                new_pts = v[np.unique(f[ids, :3])]
                self.ai_rects += [self._rect(old_pts, AI_MARGIN), self._rect(new_pts, AI_MARGIN)]
                self.ai_free.append(self._rect(old_pts, FREE_MARGIN))
                self.ai_tris += [old_tris, v[f[ids, :3]]]
                self.free_tris.append(old_tris)
                n_faces += len(ids)
            I["cf_matrix"] = I["matrix"].copy()
        self.cf = (ver, v, f, stride)
        if moved:
            self.mesh_before_ai = self.mesh_before_ai or self.mesh
            self.mesh = raycast.Mesh(v, f[:, :3])
            self.out[self.dir + "level.cform"] = cform.write(ver, v, f)
        self.done["collision"] = True
        self.report["collision"] = {"props": len(moved), "faces": n_faces,
                                    "no_faces": sum(1 for k in moved if not len(self.instances[k]["cf_faces"]))}
        return self.report["collision"]

    # ---- AI grid
    def ai_grid(self, progress=None):
        if self.moved_props("cf_matrix"):
            self.collision()
        ai = self._load_ai()
        rects = list(self.ai_rects)
        fill_c, erase_c, refresh_c = set(), set(), set()
        for mode, lo, hi in self.ai_brushes:
            if mode == "fill":
                fill_c |= ai_rebuild._cells(ai, [(lo[0], lo[2], hi[0], hi[2])])
            elif mode == "refresh":                # the ground changed here: the nodes grown again where they were
                refresh_c |= ai_rebuild._cells(ai, [(lo[0], lo[2], hi[0], hi[2])])
            else:
                P_ = ai.positions()
                inside = np.all((P_ >= np.asarray(lo)) & (P_ <= np.asarray(hi)), axis=1)
                erase_c |= set(ai.xz[inside].tolist())
            rects.append((lo[0], lo[2], hi[0], hi[2]))
        old_count = ai.count
        if not rects:
            self.report["ai"] = {"dropped": 0, "made": 0}
            self.done["ai"] = True
            return self.report["ai"]
        self.old_positions = ai.positions().copy()
        cells = free_cells = None
        if self.ai_tris:
            cells = ai_rebuild.tri_cells(ai, np.concatenate([np.asarray(t).reshape(-1, 3, 3) for t in self.ai_tris]),
                                         CELL_MARGIN)
            free_cells = ai_rebuild.tri_cells(ai, np.concatenate([np.asarray(t).reshape(-1, 3, 3)
                                                                  for t in self.free_tris]), CELL_MARGIN) \
                if self.free_tris else set()
        if fill_c or erase_c or refresh_c:         # the brushes' cells join what the collision changed
            cells = (set(cells) if cells is not None else ai_rebuild._cells(ai, self.ai_rects)) | fill_c | erase_c | refresh_c
            free_cells = (set(free_cells) if free_cells is not None else ai_rebuild._cells(ai, self.ai_free)) | fill_c
        old_to_new, info = ai_rebuild.rebuild(ai, self.mesh, rects, self.ai_free, progress, cells, free_cells,
                                              erase_c)
        self._fix_covers(rects, info["new_ids"])
        self.out[self.dir + "level.ai"] = ai.to_bytes()
        self._remap_nodes(old_to_new, old_count)
        self.ai_rects, self.ai_free, self.ai_tris, self.free_tris, self.ai_brushes = [], [], [], [], []
        self.mesh_before_ai = None
        self.done["ai"] = True
        self.last_new_ids = info["new_ids"]
        self.report["ai"] = {"dropped": info["dropped"], "made": info["made"], "nodes": ai.count,
                             "cells": info["cells"], "unchanged": info.get("unchanged", 0)}
        self.graph()
        return self.report["ai"]

    def _fix_covers(self, rects, new_ids):
        ai = self.ai
        before = self.mesh_before_ai or self.mesh
        P = ai.positions()
        lo = np.array([min(r[0] for r in rects), min(r[1] for r in rects)]) - COVER_REACH
        hi = np.array([max(r[2] for r in rects), max(r[3] for r in rects)]) + COVER_REACH
        near = np.nonzero((P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 2] >= lo[1]) & (P[:, 2] <= hi[1]))[0]
        # nodes close to the change first; far ones only see it through a few rays
        cx, cz = (lo + hi) / 2
        order = np.argsort((P[near, 0] - cx) ** 2 + (P[near, 2] - cz) ** 2)
        ids = near[order][:3000]
        ids = np.union1d(ids, new_ids)
        if not len(ids):
            return
        a = ai_rebuild.cover_raw(ai, before, P[ids])
        b = ai_rebuild.cover_raw(ai, self.mesh, P[ids])
        for ci in range(len(ai.covers)):
            cur = ai_rebuild.unpack_cover(ai.covers[ci][ids])
            ai.covers[ci][ids] = ai_rebuild.pack_cover(np.clip(cur + (b[:, ci] - a[:, ci]), 0, 1))

    def _remap_nodes(self, old_to_new, old_count):
        """Every reference to a node of this level, renumbered."""
        kind, g, allspawn = self._graph_source()
        lv = g.level(self.name)
        if lv is None:
            raise EditError(f"level {self.name} is not in the game graph")
        lid = lv["id"]
        def remap(n):
            n = int(n)
            if 0 <= n < old_count:
                m = int(old_to_new[n])
                if m >= 0:
                    return m
                m = self.ai.nearest_vertex(self.old_positions[n], radius=1e9)
                return m if m >= 0 else 0
            return n
        vs = g.level_vertices(lid)
        nodes = g.nodes()
        for v in vs:
            g.set_node(v, remap(nodes[v]))
        pts = set()
        for v in vs:
            for i in g.vertex_points(v):
                pts.add(bytes(g.points[i]["p"].tobytes()))
                g.points["node"][i] = remap(g.points["node"][i])
        if allspawn is not None:
            buf = bytearray(allspawn)
            top = {c: (o, s) for c, o, s in _chunks(allspawn)}
            if 2 in top:                    # artefact points of the anomalies: those standing on a node of this level
                o, s = top[2]
                n = struct.unpack_from("<I", buf, o)[0]
                old = self.old_positions
                for i in range(n):
                    q = o + 4 + i * 20
                    node = struct.unpack_from("<I", buf, q + 12)[0]
                    if node >= old_count:
                        continue
                    p = np.frombuffer(bytes(buf[q:q + 12]), np.float32)
                    d = np.abs(old[node] - p)
                    if (bytes(buf[q:q + 12]) in pts) or (d[0] <= 1.0 and d[2] <= 1.0 and d[1] <= 3.0):
                        struct.pack_into("<I", buf, q + 12, remap(node))
            # level changers of other levels that lead here: the node they put the actor on
            for obj in spawn.all_spawn(allspawn):
                if "level_changer" not in obj["section"].lower():
                    continue
                try:
                    _cls, _vals, _sh, ex = spawn_schema.classify(allspawn, obj["start"], obj["end"], obj["section"])
                except spawn_schema.Fail:
                    continue
                at = ex.get("next_node_at")
                gv = ex.get("next_graph")
                if at is None or gv is None or gv >= len(g.level_of()) or g.level_of()[gv] != lid:
                    continue
                struct.pack_into("<I", buf, at, remap(struct.unpack_from("<I", buf, at)[0]))
            lvl = g.level_of()
            for obj in spawn.all_spawn(allspawn):
                r = spawn.state_refs(allspawn, obj)
                if r is None:
                    continue
                gv = struct.unpack_from("<H", buf, r["graph"])[0]
                if gv < len(lvl) and lvl[gv] == lid:
                    struct.pack_into("<I", buf, r["node"], remap(struct.unpack_from("<I", buf, r["node"])[0]))
            for node_ofs, gv_ofs, _pos in spawn.patrol_points(allspawn):
                gv = struct.unpack_from("<H", buf, gv_ofs)[0]
                n = struct.unpack_from("<I", buf, node_ofs)[0]
                if n != 0xFFFFFFFF and gv < len(lvl) and lvl[gv] == lid:
                    struct.pack_into("<I", buf, node_ofs, remap(n))
            allspawn = bytes(buf)
        self._save_graph(kind, g, allspawn)

    # ---- graph
    def graph(self, progress=None):
        if self.gp_points is not None:
            return self._graph_rebuild()
        ai = self._load_ai()
        kind, g, allspawn = self._graph_source()
        lv = g.level(self.name)
        if lv is None:
            raise EditError(f"level {self.name} is not in the game graph")
        lid = lv["id"]
        vs = g.level_vertices(lid)
        P = ai.positions()
        moved = self.moved_objects("graph_matrix")
        # graph_point objects moved: their graph point goes with them; its edges (both ways) are scaled by how much
        # the shortest walk over the AI grid changed (xrAI's own lengths are not symmetric, so they are kept as a base)
        nodes0 = g.nodes().copy()
        changed = []
        for k in moved:
            I = self.instances[k]
            if I.get("section") != "graph_point":
                continue
            known = [I["obj"]["pos"], *I["obj"].get("saved", [])]
            hit = [v for v in vs if any(np.allclose(g.vertices["lp"][v], kp, atol=2e-3) for kp in known)]
            if len(hit) != 1:
                continue
            v = int(hit[0])
            new = np.asarray(I["matrix"][3, :3], np.float32)
            node = ai.vertex_id(new)
            node = node if node >= 0 else ai.nearest_vertex(new)
            if node < 0:
                continue
            g.vertices["lp"][v] = new
            g.vertices["gp"][v] = new + np.array(lv["offset"], np.float32)
            g.set_node(v, node)
            changed.append(v)
        moved_points = len(changed)
        if changed:
            L = np.where(ai.links == ai_map.NONE, -1, ai.links)
            nodes = g.nodes()
            lvl = g.level_of()
            for v in changed:
                ends = [int(g.edges["v"][e]) for e in g.vertex_edges(v)]
                same = [w for w in ends if lvl[w] == lid]
                before = game_graph.path_length(L, P, nodes0[v], [nodes0[w] for w in same])
                after = game_graph.path_length(L, P, nodes[v], [nodes[w] for w in same])
                for w in same:
                    a, b = before.get(int(nodes0[w])), after.get(int(nodes[w]))
                    if not a or b is None:
                        continue
                    k = b / a
                    for e in g.vertex_edges(v):
                        if int(g.edges["v"][e]) == w:
                            g.edges["d"][e] = np.float32(g.edges["d"][e] * k)
                    for e in g.vertex_edges(w):
                        if int(g.edges["v"][e]) == v:
                            g.edges["d"][e] = np.float32(g.edges["d"][e] * k)
        # the cross table
        nodes = g.nodes()
        ct_old = g.cross.get(lid)
        gct = None
        if ct_old is None:
            gct = self.read(self.dir + "level.gct")
            if gct is None:
                raise EditError(self.dir + "level.gct: not found")
            ct_old = game_graph.CrossTable.parse_gct(gct)
        ct = game_graph.build_cross(ai.links, ai.cell, nodes[vs], vs, ct_old.version, len(vs), ai.guid, ct_old.game_guid)
        if lid in g.cross:
            g.cross[lid] = ct
        else:
            self.out[self.dir + "level.gct"] = ct.to_gct()
        # spawn objects of this level: node (moved ones: the node under them), graph point and distance from it
        if allspawn is not None:
            buf = bytearray(allspawn)
            lvl = g.level_of()
            by_name = {}
            for k in moved:
                I = self.instances[k]
                by_name.setdefault(I["name"], []).append(I)
            touched = 0
            for obj in spawn.all_spawn(allspawn):
                r = spawn.state_refs(allspawn, obj)
                if r is None:
                    continue
                gv = struct.unpack_from("<H", buf, r["graph"])[0]
                if gv >= len(lvl) or lvl[gv] != lid:
                    continue
                n = struct.unpack_from("<I", buf, r["node"])[0]
                for I in by_name.get(obj["name"], ()):
                    known = [I["obj"]["pos"], *I["obj"].get("saved", [])]
                    if any(max(abs(a - b) for a, b in zip(obj["pos"], kp)) < 1e-3 for kp in known):
                        was_on = n < ai.count and ai.vertex_id(np.array(obj["pos"], np.float32)) == n
                        if was_on or n >= ai.count:
                            nn = ai.vertex_id(np.asarray(I["matrix"][3, :3], np.float32))
                            n = nn if nn >= 0 else n
                            struct.pack_into("<I", buf, r["node"], n)
                            touched += 1
                if n < len(ct.cells):
                    struct.pack_into("<H", buf, r["graph"], int(ct.cells["g"][n]))
                    struct.pack_into("<f", buf, r["distance"], float(ct.cells["d"][n]))
            for node_ofs, gv_ofs, _pos in spawn.patrol_points(allspawn):
                gv = struct.unpack_from("<H", buf, gv_ofs)[0]
                n = struct.unpack_from("<I", buf, node_ofs)[0]
                if n < len(ct.cells) and gv < len(lvl) and lvl[gv] == lid:
                    struct.pack_into("<H", buf, gv_ofs, int(ct.cells["g"][n]))
            allspawn = bytes(buf)
            self.report["graph_objects"] = touched
        for k in moved:
            self.instances[k]["graph_matrix"] = self.instances[k]["matrix"].copy()
        self._save_graph(kind, g, allspawn)
        self.done["graph"] = True
        self.report["graph"] = {"points": moved_points, "objects": self.report.get("graph_objects", 0),
                                "cells": len(ct.cells)}
        return self.report["graph"]

    def _graph_rebuild(self):
        """Graph points added or deleted in the scene: the level's part of the game graph again (graph_edit), the
        global numbers that moved followed through all.spawn and the other levels' cross tables."""
        from . import graph_edit
        ai = self._load_ai()
        kind, g, allspawn = self._graph_source()
        lv = g.level(self.name)
        if lv is None:
            raise EditError(f"level {self.name} is not in the game graph")
        lid = lv["id"]
        vs = g.level_vertices(lid)
        points = list(self.gp_points)
        n_old = len(vs)
        o2n, ct = graph_edit.rebuild_level(g, lid, ai, points)
        if lid not in g.cross:                     # SoC: cross tables in level.gct files
            gct = self.read(self.dir + "level.gct")
            ct0 = game_graph.CrossTable.parse_gct(gct) if gct else None
            if ct0 is not None:
                ct.version, ct.game_guid = ct0.version, ct0.game_guid
            self.out[self.dir + "level.gct"] = ct.to_gct()
            if len(points) != n_old:
                for other in g.levels:
                    if other["id"] == lid:
                        continue
                    rel = "levels/" + other["name"].lower() + "/level.gct"
                    data = self.read(rel)
                    if data is None:
                        continue
                    c2 = game_graph.CrossTable.parse_gct(data)
                    new = graph_edit.remap_ids(c2.cells["g"], o2n)
                    if not np.array_equal(new, c2.cells["g"]):
                        c2.cells["g"] = new
                        self.out[rel] = c2.to_gct()
        if allspawn is not None:
            allspawn = graph_edit.remap_all_spawn(allspawn, o2n, lid, g.level_of(), ct, ai)
        self._save_graph(kind, g, allspawn)
        self.done["graph"] = True
        self.report["graph"] = {"points": len(points), "added": sum(1 for p in points if p["old"] is None),
                                "removed": n_old - sum(1 for p in points if p["old"] is not None),
                                "cells": len(ct.cells)}
        return self.report["graph"]

    # ---- light
    def light(self, progress=None):
        if self.moved_props("cf_matrix"):
            self.collision()
        if self.sun is None:
            raise EditError("the level has no sun light")
        moved = [k for k in self.moved_props("light_matrix") if self.instances[k].get("kind") == "prop"]
        scale = relight.level_scale(self.mesh, self.instances, self.sun) if moved else None
        n = 0
        for i, k in enumerate(moved):
            if progress:
                progress(i, len(moved))
            I = self.instances[k]
            # the stored light line belongs to the original place: measured there and at the new one
            r = relight.relight(self.mesh, I, I["matrix0"], I["matrix"], self.sun, scale)
            if r is not None:
                I["c_scale_new"], I["c_bias_new"] = r
                n += 1
            I["light_matrix"] = I["matrix"].copy()
        self.done["light"] = True
        self.report["light"] = {"props": n}
        return self.report["light"]

