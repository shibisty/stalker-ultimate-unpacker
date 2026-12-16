"""A whole game packed into one solid 7z (Anomaly-1.5.3-Full.7z: 16 GB of db/*.db0 in a single LZMA2 stream) and
not enough room to unpack it. LZMA2 written by one thread has no restart points, so reaching any byte means decoding
the stream from its start. So:

1. One pass over the stream (minutes, once; remembered in the cache) keeps only the header and the file table of
   every X-Ray archive inside - a few MB - and stores the cheap archives whole (configs, scripts, models...) while
   there is room. The game tree is complete after it.
2. A file of a big archive (textures, levels, sounds) is fetched on demand: requests wait in a queue, a pass streams
   the block and cuts every requested file out as it goes by; requests that arrive for places still ahead join the
   running pass, so a level and all its textures (asked for in one go) cost one pass. Fetched files stay in the cache.
"""
import hashlib
import os
import pickle
import re
import shutil
import struct
import threading
import time

from .archive import (ACTIVITY, COMPRESSED, Archive, ArchiveError, Entry, StopStream, XrayArchive, cache_dir,
                      is_xray_name, lzhuf, lzo, parse_xray_table)

INDEX_VERSION = 1
# archives worth keeping whole during the first pass (small, read a lot); the rest is fetched file by file
CHEAP_RE = re.compile(r"(^|/)(configs?|scripts|spawns|ai|anims|shaders|files|meshes[^/]*|levels)\.db[^/]*$|/(configs|meshes)/", re.I)
SPACE_MARGIN = 1 << 30
MIN_TOTAL = 1 << 30      # smaller containers are simply unpacked block by block


def should_mount(arc):
    """A solid container holding a game's X-Ray archives, too big to be unpacked as a whole without asking."""
    if not getattr(arc, "_block_of", None) or not hasattr(arc, "stream"):
        return False
    dbs = [e for e in arc.entries if is_xray_name(e.path)]
    return len(dbs) >= 3 and sum(e.real for e in dbs) > MIN_TOTAL


def _key(path):
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|solid{INDEX_VERSION}".encode()).hexdigest()[:20]


class _Sniffer:
    """Follows the chunk chain of one X-Ray archive going by in a stream: keeps the header (0x29A) and the file
    table (chunk 1), skips the data. Optionally writes the whole archive to `keep`."""

    def __init__(self, keep=None):
        self.hb = b""
        self.cur = None    # [id, left, bytearray or None]
        self.header = None
        self.tab = None
        self.size = 0
        self.f = open(keep, "wb") if keep else None

    def feed(self, b):
        if self.f:
            self.f.write(b)
        self.size += len(b)
        i, n = 0, len(b)
        while i < n:
            if self.cur is None:
                take = b[i:i + 8 - len(self.hb)]
                self.hb += take
                i += len(take)
                if len(self.hb) == 8:
                    cid, size = struct.unpack("<II", self.hb)
                    self.hb = b""
                    keep = (cid & ~COMPRESSED) in (0x29A, 1)
                    self.cur = [cid, size, bytearray() if keep else None]
                    if size == 0:
                        self._done()
            else:
                take = min(self.cur[1], n - i)
                if self.cur[2] is not None:
                    self.cur[2] += b[i:i + take]
                self.cur[1] -= take
                i += take
                if self.cur[1] == 0:
                    self._done()

    def _done(self):
        cid, _, data = self.cur
        self.cur = None
        if data is None:
            return
        if cid & ~COMPRESSED == 0x29A:
            try:
                raw = bytes(data)
                self.header = (lzhuf.decompress(raw) if cid & COMPRESSED else raw).decode("cp1251", "replace")
            except ValueError:
                self.header = None
        elif self.tab is None:
            self.tab = (cid, bytes(data))

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


class SparseXray(Archive):
    """An X-Ray archive inside a solid container: the table is known, the data is fetched through SolidGame."""
    kind = "xray"

    def __init__(self, game, entry, header, tab):
        Archive.__init__(self, game.c.path + "/" + entry.path)
        self.name = os.path.basename(entry.path)
        self.game, self.ce = game, entry
        self.size = entry.real
        self.info, self.prefix, self.entries = parse_xray_table(self.name, self.size, header, tab)
        self.info = dict(self.info, solid="sparse")
        self._dir = os.path.join(game.dir, "files", re.sub(r"[^0-9A-Za-z_.-]+", "_", entry.path))

    def _cached(self, e):
        return os.path.join(self._dir, f"{e.offset:x}_{e.packed:x}")

    def _raw(self, e):
        p = self._cached(e)
        try:
            with open(p, "rb") as f:
                data = f.read()
            if len(data) == e.packed:
                return data
        except OSError:
            pass
        self.game.fetch([(self, e)])
        with open(p, "rb") as f:
            return f.read()

    def read(self, e):
        data = self._raw(e)
        if e.method == "lzo":
            return lzo.decompress(data, e.real)
        if e.method == "lzhuf":
            return lzhuf.decompress(data)
        return data

    def prefetch(self, entries):
        self.game.fetch([(self, e) for e in entries], wait=False)


class _Req:
    __slots__ = ("arc", "e", "buf", "got", "event", "error")

    def __init__(self, arc, e):
        self.arc, self.e = arc, e
        self.buf = bytearray(e.packed)
        self.got = 0
        self.event = threading.Event()
        self.error = None


class SolidGame:
    """The X-Ray archives of one solid container: `archives` in engine order (XrayArchive for the ones kept whole,
    SparseXray for the others), ready to be mounted."""

    def __init__(self, container, progress=None):
        self.c = container
        self.dir = os.path.join(cache_dir(), "solid", _key(container.path))
        self.dbs = [e for e in container.entries if is_xray_name(e.path) and container._block_of.get(e.offset) is not None]
        self._pos = container.block_positions()
        container.skip_in_block = {e.offset for e in self.dbs}
        self._lock = threading.Lock()
        self._pending = {}       # (archive path, offset) -> _Req
        self._worker = None
        self._last_add = 0.0
        self.archives = []
        self._load(progress)

    # ---------------------------------------------------------------- the first pass
    def _load(self, progress):
        idx_path = os.path.join(self.dir, "index.pkl")
        index = None
        try:
            with open(idx_path, "rb") as f:
                index = pickle.load(f)
        except Exception:  # noqa: BLE001
            index = None
        if index is None or set(index) != {e.offset for e in self.dbs}:
            index = self._scan(progress)
            os.makedirs(self.dir, exist_ok=True)
            with open(idx_path, "wb") as f:
                pickle.dump(index, f, 4)
        for e in self.dbs:
            header, tab, whole = index[e.offset]
            p = os.path.join(self.dir, "whole", whole) if whole else None
            if p and os.path.isfile(p) and os.path.getsize(p) == e.real:
                arc = XrayArchive(p)
                arc.name = os.path.basename(e.path)
                arc.info = dict(arc.info, solid="cached")
            elif tab is None:
                continue     # not an X-Ray archive after all
            else:
                arc = SparseXray(self, e, header, tab)
            arc.container_entry = e
            self.archives.append(arc)

    def _scan(self, progress):
        os.makedirs(os.path.join(self.dir, "whole"), exist_ok=True)
        free = shutil.disk_usage(self.dir).free - SPACE_MARGIN
        keep = set()
        for e in sorted((e for e in self.dbs if CHEAP_RE.search(e.path)), key=lambda e: e.real):
            if e.real <= free:
                keep.add(e.offset)
                free -= e.real
        total = max(1, max((self._pos[e.offset][1] + e.real for e in self.dbs), default=1))
        sniff, index, cur = {}, {}, [None]
        t0 = [time.time(), 0]

        def sink(e, b):
            s = sniff.get(e.offset)
            if s is None:
                if cur[0] is not None:
                    sniff[cur[0]].close()
                name = re.sub(r"[^0-9A-Za-z_.-]+", "_", e.path) if e.offset in keep else None
                s = sniff[e.offset] = _Sniffer(os.path.join(self.dir, "whole", name + ".part") if name else None)
                cur[0] = e.offset
            s.feed(b)
            now = time.time()
            if progress and now - t0[0] > 0.25:
                t0[0] = now
                done = self._pos[e.offset][1] + s.size
                progress(int(done * 1000 / total), 1000, f"{self.c.name}: {e.path}")
        ACTIVITY.update(text=f"{self.c.name}: reading the archive tables", pct=0)
        try:
            self.c.stream(self.dbs, sink)
        finally:
            ACTIVITY.update(text="", pct=-1)
            for s in sniff.values():
                s.close()
        for e in self.dbs:
            s = sniff.get(e.offset)
            if s is None or s.size != e.real:
                raise ArchiveError(f"{self.c.name}: the stream ended inside {e.path}")
            whole = None
            if e.offset in keep:
                name = re.sub(r"[^0-9A-Za-z_.-]+", "_", e.path)
                os.replace(os.path.join(self.dir, "whole", name + ".part"), os.path.join(self.dir, "whole", name))
                whole = name
            index[e.offset] = (s.header, s.tab, whole)
        return index

    # ---------------------------------------------------------------- fetching files
    def _order(self, arc):
        return self._pos.get(arc.ce.offset, (0, 0))[1]

    def fetch(self, items, wait=True):
        """items: [(SparseXray, entry)]. Queues the ones not cached yet; with wait=True returns when they are."""
        mine = []
        with self._lock:
            for arc, e in items:
                if os.path.isfile(arc._cached(e)):
                    continue
                if e.offset + e.packed > arc.size:
                    raise ArchiveError(f"{arc.name}: {e.path} lies beyond the end of the archive")
                q = self._pending.setdefault(arc.ce.offset, {})
                r = q.get(e.offset)
                if r is None:
                    r = q[e.offset] = _Req(arc, e)
                mine.append(r)
            if mine:
                self._last_add = time.time()
                if self._worker is None or not self._worker.is_alive():
                    self._worker = threading.Thread(target=self._run, name="solid-stream", daemon=True)
                    self._worker.start()
        if not wait:
            return
        for r in mine:
            r.event.wait()
            if r.error:
                raise ArchiveError(r.error)

    def _run(self):
        time.sleep(0.3)   # requests come in bursts (one per archive, a thread pool): start from the earliest of them
        while True:
            with self._lock:
                for k in [k for k, q in self._pending.items() if not q]:
                    del self._pending[k]
                if not self._pending:
                    self._worker = None
                    return
                for q in self._pending.values():
                    for r in q.values():
                        r.got = 0          # a file met half-way in the last pass is cut out again whole
                first = min(self._pos[k][1] for k in self._pending)
            dbs = [a.ce for a in self.archives if isinstance(a, SparseXray) and self._order(a) >= first]
            try:
                self._pass(dbs)
            except Exception as ex:  # noqa: BLE001 - every waiting reader gets the error
                with self._lock:
                    for q in self._pending.values():
                        for r in q.values():
                            r.error = str(ex)
                            r.event.set()
                    self._pending.clear()

    def _pass(self, dbs):
        state = {"e": None, "pos": 0, "t": 0.0}
        total = max(1, max((self._pos[e.offset][1] + e.real for e in dbs), default=1))

        def sink(ce, b):
            if state["e"] != ce.offset:
                state["e"], state["pos"] = ce.offset, 0
            pos, n = state["pos"], len(b)
            state["pos"] = pos + n
            with self._lock:
                q = self._pending.get(ce.offset)
                mine = [r for r in q.values() if r.e.offset < pos + n and r.e.offset + r.e.packed > pos] if q else ()
            for r in mine:
                a = max(r.e.offset, pos)
                z = min(r.e.offset + r.e.packed, pos + n)
                r.buf[a - r.e.offset:z - r.e.offset] = b[a - pos:z - pos]
                r.got += z - a
                if r.got >= r.e.packed:
                    os.makedirs(r.arc._dir, exist_ok=True)
                    tmp = r.arc._cached(r.e) + ".part"
                    with open(tmp, "wb") as f:
                        f.write(r.buf)
                    os.replace(tmp, r.arc._cached(r.e))
                    with self._lock:
                        q.pop(r.e.offset, None)
                    r.buf = None
                    r.event.set()
            now = time.time()
            if now - state["t"] > 0.25:
                state["t"] = now
                here = self._pos[ce.offset][1]
                with self._lock:
                    ahead = any(self._pos[k][1] > here or (k == ce.offset and any(
                        r.e.offset + r.e.packed > state["pos"] for r in q2.values())) for k, q2 in self._pending.items() if q2)
                    waiting = sum(len(q2) for q2 in self._pending.values())
                    idle = now - self._last_add
                ACTIVITY.update(text=f"{self.c.name}: {ce.path} ({waiting})", pct=int((here + state["pos"]) * 100 / total))
                if not ahead and idle > 3:   # nothing more to cut out of the rest of the stream
                    raise StopStream
        try:
            self.c.stream(dbs, sink)
        finally:
            ACTIVITY.update(text="", pct=-1)
