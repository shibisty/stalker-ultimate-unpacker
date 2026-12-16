"""The game graph (graph points of all levels, their links and the cross tables "AI node -> nearest graph point")
and what refers to AI nodes in all.spawn.

Where it lives: CoP - all.spawn chunk 4; CS - gamedata/game.graph (cross tables inside, version 9); SoC -
gamedata/game.graph (version 8) and levels/<name>/level.gct for each level.
Layout: header (u8 version, u16 vertices, u32 edges, u32 death points, guid, u8 levels, levels {stringZ name,
vec3 offset, u8 id, stringZ section, guid}), vertices (42 bytes: local point, global point, u32 level id:8 |
node:24, u8 types[4], u32 edge offset, u32 death point offset, u8 edges, u8 death points), edges {u16 vertex,
float distance}, death points {vec3, u32 node, float distance}, then (v9+) per level in id order: u32 size + cross
table (u32 version, u32 nodes, u32 graph points, guid level, guid game) + cells {u16 graph point, float distance}.

The cross table is built as xrAI does (xrCrossTable.cpp): a breadth-first walk over node links from every graph
point of the level; each node takes the nearest graph point (fewest steps, the lowest number on a tie), the distance
is steps x cell size; a node no graph point reaches takes the level's first point and 2^32-1 steps; a graph point's
own node always takes that point."""
import heapq
import struct

import numpy as np

VERTEX = np.dtype([("lp", "<f4", 3), ("gp", "<f4", 3), ("ln", "<u4"), ("types", "u1", 4), ("eo", "<u4"), ("po", "<u4"),
                   ("nc", "u1"), ("dc", "u1")])
EDGE = np.dtype([("v", "<u2"), ("d", "<f4")])
POINT = np.dtype([("p", "<f4", 3), ("node", "<u4"), ("d", "<f4")])
CELL = np.dtype([("g", "<u2"), ("d", "<f4")])
CT_HDR = struct.Struct("<III16s16s")
UNREACHED = 4294967295


class GraphError(ValueError):
    pass


def _cstr(b, p):
    e = b.index(b"\0", p)
    return b[p:e].decode("cp1251", "replace"), e + 1


class CrossTable:
    def __init__(self, version, nodes, points, level_guid, game_guid, cells):
        self.version, self.level_guid, self.game_guid = version, level_guid, game_guid
        self.points = points
        self.cells = cells

    @classmethod
    def parse(cls, data, p=0):
        v, n, g, lg, gg = CT_HDR.unpack_from(data, p)
        cells = np.frombuffer(data, CELL, n, p + CT_HDR.size).copy()
        return cls(v, n, g, lg, gg, cells)

    def to_bytes(self):
        return CT_HDR.pack(self.version, len(self.cells), self.points, self.level_guid, self.game_guid) + self.cells.tobytes()

    # SoC: levels/<name>/level.gct, chunks 0 (header) and 1 (cells)
    @classmethod
    def parse_gct(cls, data):
        ch, p = {}, 0
        while p + 8 <= len(data):
            c, s = struct.unpack_from("<II", data, p)
            ch[c] = (p + 8, s)
            p += 8 + s
        if 0 not in ch or 1 not in ch:
            raise GraphError("not a cross table")
        v, n, g, lg, gg = CT_HDR.unpack_from(data, ch[0][0])
        cells = np.frombuffer(data, CELL, n, ch[1][0]).copy()
        return cls(v, n, g, lg, gg, cells)

    def to_gct(self):
        h = CT_HDR.pack(self.version, len(self.cells), self.points, self.level_guid, self.game_guid)
        c = self.cells.tobytes()
        return struct.pack("<II", 0, len(h)) + h + struct.pack("<II", 1, len(c)) + c


class GameGraph:
    def __init__(self, data):
        self.raw = data
        p = 0
        self.version, nv, ne, nd = struct.unpack_from("<BHII", data, p)
        p += 11
        self.guid = data[p:p + 16]
        p += 16
        nl = data[p]
        p += 1
        self.levels = []
        for _ in range(nl):
            name, p = _cstr(data, p)
            off = struct.unpack_from("<3f", data, p)
            p += 12
            lid = data[p]
            p += 1
            sec, p = _cstr(data, p)
            g = data[p:p + 16]
            p += 16
            self.levels.append({"name": name, "offset": off, "id": lid, "section": sec, "guid": g})
        self.head = data[:p]
        self.vertices = np.frombuffer(data, VERTEX, nv, p).copy()
        p += nv * VERTEX.itemsize
        self.edges = np.frombuffer(data, EDGE, ne, p).copy()
        p += ne * EDGE.itemsize
        self.points = np.frombuffer(data, POINT, nd, p).copy()
        p += nd * POINT.itemsize
        self.cross = {}
        if self.version >= 9 and p < len(data):
            for lv in sorted(self.levels, key=lambda x: x["id"]):
                size = struct.unpack_from("<I", data, p)[0]
                self.cross[lv["id"]] = CrossTable.parse(data, p + 4)
                p += size
        self.tail = data[p:]

    def to_bytes(self):
        out = [self.head, self.vertices.tobytes(), self.edges.tobytes(), self.points.tobytes()]
        if self.cross:
            for lv in sorted(self.levels, key=lambda x: x["id"]):
                b = self.cross[lv["id"]].to_bytes()
                out.append(struct.pack("<I", len(b) + 4) + b)
        out.append(self.tail)
        return b"".join(out)

    # ---- queries
    def level(self, name):
        for lv in self.levels:
            if lv["name"].lower() == name.lower():
                return lv
        return None

    def level_of(self):
        return (self.vertices["ln"] & 0xFF).astype(np.int64)

    def nodes(self):
        return (self.vertices["ln"] >> 8).astype(np.int64)

    def set_node(self, v, node):
        self.vertices["ln"][v] = (self.vertices["ln"][v] & 0xFF) | (np.uint32(node) << np.uint32(8))

    def level_vertices(self, lid):
        return np.nonzero(self.level_of() == lid)[0]

    def vertex_points(self, v):
        """Indices into self.points of vertex v's death points."""
        base = len(self.vertices) * VERTEX.itemsize + len(self.edges) * EDGE.itemsize
        a = (int(self.vertices["po"][v]) - base) // POINT.itemsize
        return np.arange(a, a + int(self.vertices["dc"][v]))

    def vertex_edges(self, v):
        base = len(self.vertices) * VERTEX.itemsize
        a = (int(self.vertices["eo"][v]) - base) // EDGE.itemsize
        return np.arange(a, a + int(self.vertices["nc"][v]))


def build_cross(links, cell, sources, labels, version, points, level_guid, game_guid):
    """links: (N, 4) node links (-1 / 0x7fffff none); sources: nodes of the level's graph points; labels: their
    global numbers (in order: the first is the level's first point). -> CrossTable"""
    N = len(links)
    L = np.where((links < 0) | (links >= N), -1, links).astype(np.int64)
    steps = np.full(N, -1, np.int64)
    lab = np.full(N, 65535, np.int64)
    src = np.asarray(sources, np.int64)
    lbl = np.asarray(labels, np.int64)
    valid = (src >= 0) & (src < N)
    src, lbl = src[valid], lbl[valid]
    np.minimum.at(lab, src, lbl)
    front = np.unique(src)
    steps[front] = 0
    d = 0
    while len(front):
        nb = L[front]                                    # (k, 4)
        fl = np.repeat(lab[front], 4)
        nb = nb.ravel()
        ok = nb >= 0
        nb, fl = nb[ok], fl[ok]
        new = steps[nb] < 0
        nb, fl = nb[new], fl[new]
        if not len(nb):
            break
        d += 1
        order = np.lexsort((fl, nb))
        nb, fl = nb[order], fl[order]
        first = np.r_[True, nb[1:] != nb[:-1]]
        front = nb[first]
        lab[front] = fl[first]
        steps[front] = d
    cells = np.zeros(N, CELL)
    unreached = steps < 0
    cells["g"] = np.where(unreached, labels[0] if len(labels) else 0, lab)
    cells["d"] = np.where(unreached, np.float32(UNREACHED) * np.float32(cell), steps.astype(np.float32) * np.float32(cell))
    for s, g in zip(src, lbl):          # graph points too close to each other: a point's own node is its own
        cells["g"][s] = g
        cells["d"][s] = 0
    return CrossTable(version, N, len(labels), level_guid, game_guid, cells)


def path_length(links, pos, start, goals, limit=2000.0):
    """Shortest path (metres, over node links, edge = distance between node centres) from start to each goal."""
    goals = set(int(g) for g in goals)
    out = {}
    dist = {int(start): 0.0}
    heap = [(0.0, int(start))]
    while heap and goals - out.keys():
        d, n = heapq.heappop(heap)
        if d > dist.get(n, np.inf) or d > limit:
            continue
        if n in goals:
            out[n] = d
        for m in links[n]:
            m = int(m)
            if m < 0 or m >= len(links):
                continue
            nd = d + float(np.linalg.norm(pos[m] - pos[n]))
            if nd < dist.get(m, np.inf):
                dist[m] = nd
                heapq.heappush(heap, (nd, m))
    return out
