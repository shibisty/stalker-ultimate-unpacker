"""What an export starts from: the game's own files, not what an earlier export wrote.

Every export into a folder records the files it wrote in `suu_export.json` there (path from the gamedata root ->
sha1 of what was written). A file that still has that hash is ours; reading the *base* of such a file gives what the
game had before our first export: the loose file that stood there then (kept as `<file>.suu_base`), or the archive's
copy, or None if there was none. A loose file that is not ours (the user's mod, or ours changed by hand) is itself the
base, and it is kept as `.suu_base` before an export overwrites it.

So an export from the SDK scene is always "base + the scene's edits": exporting twice gives the same files, and an
error of an earlier export does not carry into the next one."""
import hashlib
import json
import os

MANIFEST = "suu_export.json"
BASE_EXT = ".suu_base"


def _sha1(data):
    return hashlib.sha1(data).hexdigest()


def _file_sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Manifest:
    def __init__(self, disk_root):
        self.disk = disk_root
        self.path = os.path.join(disk_root, MANIFEST)
        self.files = {}
        try:
            with open(self.path, encoding="utf-8") as f:
                self.files = dict(json.load(f).get("files", {}))
        except (OSError, ValueError):
            self.files = {}

    def full(self, rel):
        return os.path.join(self.disk, *rel.split("/"))

    def _key(self, rel):
        low = rel.lower()
        return next((k for k in self.files if k.lower() == low), rel)

    def ours(self, rel):
        h = self.files.get(self._key(rel))
        p = self.full(self._key(rel))
        if not h or not os.path.isfile(p):
            return False
        try:
            return _file_sha1(p) == h
        except OSError:
            return False

    def before_write(self, files):
        """Loose files that are not ours and are about to be replaced become the base."""
        for rel in files:
            p = self.full(rel)
            if os.path.isfile(p) and not self.ours(rel):
                with open(p, "rb") as f:
                    data = f.read()
                with open(p + BASE_EXT, "wb") as f:
                    f.write(data)

    def after_write(self, files, removed=()):
        for rel, data in files.items():
            self.files.pop(self._key(rel), None)
            self.files[rel] = _sha1(data)
        for rel in removed:
            self.files.pop(self._key(rel), None)
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "files": self.files}, f, indent=1)
        except OSError:
            pass


class Base:
    """read(rel) of the game as it was before our exports. vfs: the mounted game; root: where gamedata is inside it
    ("gamedata/" or ""); disk_root: that gamedata on disk (None: not a folder - plain reads)."""

    def __init__(self, vfs, root, disk_root):
        self.vfs, self.root = vfs, root
        self.disk = disk_root
        self.manifest = Manifest(disk_root) if disk_root and os.path.isdir(disk_root) else None
        self._tables = {}

    def ours(self, rel):
        return self.manifest is not None and self.manifest.ours(rel)

    def read(self, rel):
        if self.ours(rel):
            p = self.manifest.full(rel) + BASE_EXT
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    return f.read()
            return self.archive_read(rel)
        n = self.vfs.find(self.root + rel)
        return n.read() if n is not None and not n.is_dir else None

    def archive_read(self, rel):
        """The copy of the newest archive that has the file (loose files skipped), or None."""
        key = (self.root + rel).replace("\\", "/").lower()
        for arc in reversed(self.vfs.archives):
            t = self._tables.get(id(arc))
            if t is None:
                t = self._tables[id(arc)] = {(arc.prefix + e.path).replace("\\", "/").lower(): e for e in arc.entries}
            e = t.get(key)
            if e is not None:
                return arc.read(e)
        return None

    def stale(self, prefixes, written):
        """Our files under the given prefixes that this export does not write: {rel: base bytes or None (the game
        had no such file: delete it)}. Leaving them would mix an older export with this one."""
        out = {}
        if self.manifest is None:
            return out
        low = {w.lower() for w in written}
        for rel in list(self.manifest.files):
            if rel.lower() in low or not any(rel.lower().startswith(p.lower()) for p in prefixes):
                continue
            if self.ours(rel):
                out[rel] = self.read(rel)
        return out


def disk_gamedata(vfs, root):
    """The gamedata folder on disk for a VFS root ("gamedata/"), even if it does not exist yet; None if the game is
    not a folder."""
    base = vfs.root.disk
    if not base:
        return None
    return os.path.join(base, *[p for p in root.split("/") if p])


# ---- shared files: the edited level's part taken from the base, the rest (other levels' exports) kept
SHARED = ("spawns/all.spawn", "game.graph")


def _pack(chunks):
    import struct
    return b"".join(struct.pack("<II", c, len(p)) + p for c, p in chunks)


def _vertices(data):
    """all.spawn -> (top [(id, payload)], spawn-graph chunks [(id, payload)], [(vertex id, payload, packet dict)])."""
    from . import spawn
    top = [(c, data[o:o + s]) for c, o, s in spawn._chunks(data, 0, len(data)) or []]
    sp = dict(top).get(1)
    lvl = [(c, sp[o:o + s]) for c, o, s in spawn._chunks(sp, 0, len(sp)) or []] if sp else []
    verts = []
    vb = dict(lvl).get(1)
    for c, o, s in (spawn._chunks(vb, 0, len(vb)) or []) if vb else []:
        pay = vb[o:o + s]
        obj = None
        v = {cc: (oo, ss) for cc, oo, ss in spawn._chunks(pay, 0, len(pay)) or []}
        if 1 in v:
            w = {cc: (oo, ss) for cc, oo, ss in spawn._chunks(pay, v[1][0], v[1][0] + v[1][1]) or []}
            if 0 in w:
                obj = spawn.packet(pay, w[0][0] + 2, w[0][0] + w[0][1])
        verts.append((c, pay, obj))
    return top, lvl, verts


class LevelBase(Base):
    """The base for exporting one level: its own files from the base, the shared files (all.spawn, game.graph) as
    they are now but with this level's part (its objects, patrol and artefact points, graph points' nodes, cross
    table, level changers' destinations here) as the base has it - other levels' exports stay. Files of other levels:
    as they are now."""

    def __init__(self, vfs, root, disk_root, level_dir):
        super().__init__(vfs, root, disk_root)
        self.level_dir = level_dir.rstrip("/") + "/"
        self.name = self.level_dir.rstrip("/").split("/")[-1]
        self._cache = {}

    def current(self, rel):
        n = self.vfs.find(self.root + rel)
        return n.read() if n is not None and not n.is_dir else None

    def read(self, rel):
        if rel in self._cache:
            return self._cache[rel]
        if rel.lower().startswith(self.level_dir.lower()):
            r = super().read(rel)
        elif rel in SHARED:
            r = self._shared(rel)
        else:
            r = self.current(rel)
        self._cache[rel] = r
        return r

    def merged(self):
        """Shared files whose merged form differs from what is on disk now: {rel: bytes} (they must be written even
        when the export changes nothing else in them)."""
        out = {}
        for rel in SHARED:
            m = self.read(rel)
            if m is not None and m != self.current(rel):
                out[rel] = m
        return out

    # -- merging
    def _shared(self, rel):
        cur = self.current(rel)
        if cur is None or not self.ours(rel):
            return cur
        base = super().read(rel)
        if base is None:
            return cur
        try:
            if rel == "game.graph":
                return self._merge_graph_file(cur, base)
            return self._merge_allspawn(cur, base)
        except Exception:  # noqa: BLE001 - a file we cannot merge is taken whole from the base
            return base

    def _graph_and_ai(self):
        from . import ai_map, game_graph
        if "_ga" in self._cache:
            return self._cache["_ga"]
        g_bytes = super().read("game.graph")
        a_base = super().read("spawns/all.spawn")
        g = None
        if a_base is not None:
            top = {c: p for c, p in _vertices(a_base)[0]}
            if 4 in top:
                g = game_graph.GameGraph(top[4])
        if g is None and g_bytes is not None:
            g = game_graph.GameGraph(g_bytes)
        ai_b = super().read(self.level_dir + "level.ai")
        ai = ai_map.LevelAI(ai_b) if ai_b else None
        lv = g.level(self.name) if g is not None else None
        ct = None
        if lv is not None:
            ct = g.cross.get(lv["id"])
            if ct is None:
                gct = super().read(self.level_dir + "level.gct")
                ct = game_graph.CrossTable.parse_gct(gct) if gct else None
        r = (g, lv["id"] if lv else None, ai, ct)
        self._cache["_ga"] = r
        return r

    @staticmethod
    def _merge_graph(cur_g, base_g, lid):
        vs = base_g.level_vertices(lid)
        cur_g.vertices["ln"][vs] = base_g.vertices["ln"][vs]
        for v in vs:
            ix = base_g.vertex_points(v)
            cur_g.points["node"][ix] = base_g.points["node"][ix]
        if lid in base_g.cross:
            cur_g.cross[lid] = base_g.cross[lid]
        return cur_g

    def _merge_graph_file(self, cur, base):
        from . import game_graph
        g, lid, _ai, _ct = self._graph_and_ai()
        if lid is None:
            return cur
        return self._merge_graph(game_graph.GameGraph(cur), game_graph.GameGraph(base), lid).to_bytes()

    def _merge_allspawn(self, cur, base):
        import struct

        import numpy as np

        from . import game_graph, spawn, spawn_schema
        g, lid, ai, ct = self._graph_and_ai()
        if lid is None or g is None:
            return cur
        lvl_of = g.level_of()

        def on_level(gv):
            return gv < len(lvl_of) and lvl_of[gv] == lid
        top_c, lvl_c, vc = _vertices(cur)
        _top_b, _lvl_b, vb = _vertices(base)
        out_v = []
        for i, (cid, pay, obj) in enumerate(vc):
            bobj = vb[i][2] if i < len(vb) else None
            if obj is None:
                out_v.append((cid, pay))
                continue
            r = spawn.state_refs(pay, obj)
            gv = struct.unpack_from("<H", pay, r["graph"])[0] if r else 0xFFFF
            if bobj is not None and bobj["name"] == obj["name"] and bobj["section"] == obj["section"]:
                bpay = vb[i][1]
                br = spawn.state_refs(bpay, bobj)
                bgv = struct.unpack_from("<H", bpay, br["graph"])[0] if br else 0xFFFF
                if on_level(bgv) or on_level(gv):
                    out_v.append((cid, bpay))          # this level's object: as the base has it
                    continue
                if "level_changer" in obj["section"].lower():  # another level's changer leading here
                    pay = self._changer_dest(pay, obj, bpay, bobj, on_level, spawn_schema)
                out_v.append((cid, pay))
                continue
            if r is not None and on_level(gv) and ai is not None:
                # placed by an earlier export (not in the base): its node and graph point on the base's grid
                p = bytearray(pay)
                n = ai.nearest_vertex(np.asarray(obj["pos"], np.float32), radius=50.0)
                if n >= 0:
                    struct.pack_into("<I", p, r["node"], n)
                    if ct is not None and n < len(ct.cells):
                        struct.pack_into("<H", p, r["graph"], int(ct.cells["g"][n]))
                        struct.pack_into("<f", p, r["distance"], float(ct.cells["d"][n]))
                pay = bytes(p)
            out_v.append((cid, pay))
        lvl_new = [(c, _pack(out_v) if c == 1 else p) for c, p in lvl_c]
        top = [(c, _pack(lvl_new) if c == 1 else p) for c, p in top_c]
        data = bytearray(_pack(top))
        # artefact points and patrol points of this level: the base's nodes (and graph points)
        tops = {c: (o, s) for c, o, s in spawn._chunks(bytes(data), 0, len(data))}
        btop = {c: (o, s) for c, o, s in spawn._chunks(base, 0, len(base))}
        if 2 in tops and 2 in btop and ai is not None:
            o, _s = tops[2]
            bo, _bs = btop[2]
            n = struct.unpack_from("<I", data, o)[0]
            if n == struct.unpack_from("<I", base, bo)[0]:
                P = ai.positions()
                for i in range(n):
                    q, bq = o + 4 + i * 20, bo + 4 + i * 20
                    node = struct.unpack_from("<I", base, bq + 12)[0]
                    if node < len(P):
                        pt = np.frombuffer(base[bq:bq + 12], np.float32)
                        d = np.abs(P[node] - pt)
                        if d[0] <= 1.0 and d[2] <= 1.0 and d[1] <= 3.0:
                            data[q:q + 20] = base[bq:bq + 20]
        pc, pb = spawn.patrol_points(bytes(data)), spawn.patrol_points(base)
        # matched by place: exports add paths (artefact ways) and take points out of paths (deleted way points)
        at = {}
        for bno, bgo, bp in pb:
            at.setdefault(tuple(round(float(x), 4) for x in bp), (bno, bgo))
        for no, go, p_ in pc:
            hit = at.get(tuple(round(float(x), 4) for x in p_))
            if hit is not None and on_level(struct.unpack_from("<H", base, hit[1])[0]):
                bno, bgo = hit
                data[no:no + 4] = base[bno:bno + 4]
                data[go:go + 2] = base[bgo:bgo + 2]
        if 4 in tops and 4 in btop:            # CoP: the graph lives here
            o, s = tops[4]
            bo, bs = btop[4]
            gg = self._merge_graph(game_graph.GameGraph(bytes(data[o:o + s])), game_graph.GameGraph(base[bo:bo + bs]),
                                   lid).to_bytes()
            chunks = [(c, gg if c == 4 else bytes(data[oo:oo + ss])) for c, oo, ss in spawn._chunks(bytes(data), 0, len(data))]
            return _pack(chunks)
        return bytes(data)

    @staticmethod
    def _changer_dest(pay, obj, bpay, bobj, on_level, spawn_schema):
        try:
            _c, _v, _s, ex = spawn_schema.classify(pay, obj["start"], obj["end"], obj["section"])
            _c, _v, _s, bex = spawn_schema.classify(bpay, bobj["start"], bobj["end"], bobj["section"])
        except spawn_schema.Fail:
            return pay
        at, bat = ex.get("next_node_at"), bex.get("next_node_at")
        if at is None or bat is None or not on_level(bex.get("next_graph", 0xFFFF)):
            return pay
        p = bytearray(pay)
        p[at:at + 4] = bpay[bat:bat + 4]
        return bytes(p)
