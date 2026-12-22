"""Valve VPK v1 / v2 (Source 1 and Source 2): <name>_dir.vpk (the tree, small files inline) + <name>_NNN.vpk
parts, or one file holding everything (CS2's maps/<map>.vpk). After gmvjs packages/source1 vpk.ts."""
import os
import re
import struct
import threading

MAGIC = 0x55AA1234
PART_RE = re.compile(r"^(.*)_(dir|\d{3})\.vpk$", re.I)


class VPKError(ValueError):
    pass


class VPK:
    """files: {path lower "/": (archive, offset, length, preload offset, preload length)}; read(path)"""

    def __init__(self, path):
        self.path = path
        m = PART_RE.match(os.path.basename(path))
        self.base = os.path.join(os.path.dirname(path), m.group(1)) if m else None
        with open(path, "rb") as f:
            head = f.read(28)
            if len(head) < 12 or struct.unpack_from("<I", head)[0] != MAGIC:
                raise VPKError(f"{path}: not a VPK")
            ver, tree_size = struct.unpack_from("<II", head, 4)
            if ver not in (1, 2):
                raise VPKError(f"{path}: VPK version {ver}")
            self.header = 28 if ver == 2 else 12
            f.seek(self.header)
            self.tree = f.read(tree_size)
        self.data_base = self.header + tree_size
        self.files = {}
        t, p = self.tree, 0

        def s():
            nonlocal p
            e = t.index(b"\0", p)
            v = t[p:e].decode("utf-8", "replace")
            p = e + 1
            return v
        while True:
            ext = s()
            if not ext:
                break
            while True:
                d = s()
                if not d:
                    break
                while True:
                    name = s()
                    if not name:
                        break
                    _crc, pre, arc, off, ln = struct.unpack_from("<IHHII", t, p)
                    p += 18
                    dd = "" if d == " " else d
                    nn = "" if name == " " else name
                    ee = "" if ext == " " else ext
                    path_ = ((dd + "/") if dd else "") + nn + (("." + ee) if ee else "")
                    self.files[path_.lower()] = (arc, off, ln, p, pre)
                    p += pre
        self._handles = {}
        self._lock = threading.Lock()

    def _file(self, arc):
        if arc == 0x7FFF:
            return self.path, self.data_base
        if self.base is None:
            raise VPKError(f"{self.path}: part {arc} without a _dir")
        return f"{self.base}_{arc:03d}.vpk", 0

    def read(self, path):
        e = self.files.get(path.replace("\\", "/").lower())
        if e is None:
            return None
        arc, off, ln, po, pre = e
        out = self.tree[po:po + pre]
        if ln:
            fn, base = self._file(arc)
            with self._lock:
                h = self._handles.get(fn)
                if h is None:
                    h = self._handles[fn] = open(fn, "rb")
                h.seek(base + off)
                out += h.read(ln)
        return out

    def size(self, path):
        e = self.files.get(path)
        return (e[2] + e[4]) if e else 0

    def close(self):
        with self._lock:
            for h in self._handles.values():
                h.close()
            self._handles.clear()


def vfs_archive(path, kind="vpk", game=""):
    """a VPK as the file tree's archive (core.archive.Archive); .vpk is the VPK"""
    from ...core.archive import Archive, Entry

    class _A(Archive):
        def __init__(self):
            super().__init__(path)
            self.kind, self.game = kind, game
            self.name = os.path.basename(path)
            self.vpk = VPK(path)
            for p in sorted(self.vpk.files):
                n = self.vpk.size(p)
                self.entries.append(Entry(p, 0, n, n, "store"))
            self.info = {"layout": "Valve VPK", "files": len(self.entries)}

        def read(self, e):
            return self.vpk.read(e.path) or b""

        def close(self):
            self.vpk.close()
    return _A()
