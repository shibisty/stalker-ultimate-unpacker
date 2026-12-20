"""Archives: X-Ray (.db/.xdb of the games and mods, .xrp/.xp of the builds) and general containers (zip, 7z, rar).

X-Ray archive = chain of chunks [id u32, size u32]: 0x29A text [header] (CS/CoP), 0 data, 1 file table
(flag 0x80000000 = LZHUF-packed; Shadow of Chernobyl additionally encrypts it).
Table layouts:
  game   u16 len | u32 real | u32 packed | u32 crc | name | u32 offset                  (SoC, CS, CoP, mods)
  build  name\\0 | u32 crc | u32 offset | u32 real | u32 packed                        (builds 2559-2947)
  xp     name\\0 | u32 offset | u32 real | u32 packed                                  (.xp*, builds 1469-2232)
  xrp    name\\0 | u32 stored | u32 offset | u32 size      (stored=0: the file is LZHUF) (.xrp, builds up to 1465)
Packed files (real != packed) are LZO1X."""
import hashlib
import os
import pickle
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import zipfile

from . import crypt, lzhuf, lzo

COMPRESSED = 0x80000000
XRAY_RE = re.compile(r"\.(x?db[0-9a-z_]{0,12}|xrp|xp\d{0,2})$", re.I)   # .xp, .xp0 ... .xp10 (not .xprj)
CONTAINER_RE = re.compile(r"\.(zip|7z|rar|pk3|pk4|001)$", re.I)
# spare X-Ray archives a mod launcher copies over gamedata.db* (OLR configurator: _appdata_/configi/*.zzz):
# browsable, but never mounted into the game - the engine does not read them
SPARE_RE = re.compile(r"\.zzz$", re.I)


class ArchiveError(Exception):
    pass


class Entry:
    __slots__ = ("path", "offset", "real", "packed", "method", "crc")

    def __init__(self, path, offset, real, packed, method, crc=None):
        self.path, self.offset, self.real, self.packed, self.method, self.crc = path, offset, real, packed, method, crc


def norm(p: str) -> str:
    return p.replace("\\", "/").strip("/")


def is_xray_name(name: str) -> bool:
    return bool(XRAY_RE.search(name)) and not name.lower().endswith("thumbs.db")


def is_container_name(name: str) -> bool:
    return bool(CONTAINER_RE.search(name))


def is_archive_name(name: str) -> bool:
    return is_xray_name(name) or is_container_name(name) or bool(SPARE_RE.search(name)) or _plugin_archive_name(name)


def _plugin_archive_name(name):
    from . import plugin_api
    return any(p.is_archive_name(name) for p in plugin_api.plugins())


_CACHE_ROOT = None


def default_cache_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "StalkerUltimateUnpacker")


def set_cache_dir(path):
    """The cache folder (parsed tables, nested archives, unpacked blocks of 7z/rar); None = the default one."""
    global _CACHE_ROOT
    _CACHE_ROOT = path or None


def cache_dir() -> str:
    d = _CACHE_ROOT or default_cache_dir()
    os.makedirs(d, exist_ok=True)
    return d


# What a long archive operation is doing now: the UI shows it ({"text", "pct"}; empty text = idle)
ACTIVITY = {"text": "", "pct": -1}


# ------------------------------------------------------------------ X-Ray
def _names(t, q):
    e = t.index(b"\0", q)
    return t[q:e].decode("cp1251", "replace"), e + 1


def parse_game(t, fsize):
    out, q, n = [], 0, len(t)
    while q + 2 <= n:
        bs = t[q] | (t[q + 1] << 8)
        if bs < 16 or q + 2 + bs > n:
            raise ArchiveError("bad table")
        real, packed, crc = struct.unpack_from("<III", t, q + 2)
        name = t[q + 14:q + bs - 2].decode("cp1251", "replace")
        off = struct.unpack_from("<I", t, q + bs - 2)[0]
        q += 2 + bs
        if not real and not packed:
            continue
        if off + packed > fsize:
            raise ArchiveError("entry outside the file")
        out.append(Entry(norm(name), off, real, packed, "lzo" if real != packed else None, crc))
    return out


def parse_build(t, fsize):
    out, q, n = [], 0, len(t)
    while q < n:
        name, q = _names(t, q)
        if q + 16 > n:
            raise ArchiveError("table is cut")
        crc, off, real, packed = struct.unpack_from("<IIII", t, q)
        q += 16
        if not name or off + packed > fsize or packed > real * 2 + 64:
            raise ArchiveError("not a build table")
        if real or packed:
            out.append(Entry(norm(name), off, real, packed, "lzo" if real != packed else None, crc))
    return out


def parse_xp(t, fsize):
    out, q, n = [], 0, len(t)
    while q < n:
        name, q = _names(t, q)
        if q + 12 > n:
            raise ArchiveError("table is cut")
        off, real, packed = struct.unpack_from("<III", t, q)
        q += 12
        if off + packed > fsize or packed > real * 2 + 64:
            raise ArchiveError("not an .xp table")
        if real or packed:
            out.append(Entry(norm(name), off, real, packed, "lzo" if real != packed else None))
    return out


def parse_xrp(t, fsize):
    out, q, n = [], 0, len(t)
    while q < n:
        name, q = _names(t, q)
        if q + 12 > n:
            raise ArchiveError("table is cut")
        stored, off, size = struct.unpack_from("<III", t, q)
        q += 12
        if stored > 1 or off + size > fsize:
            raise ArchiveError("not an .xrp table")
        out.append(Entry(norm(name), off, size if stored else -1, size, None if stored else "lzhuf"))
    return out


class Archive:
    """Base: `entries`, `read(entry)`, `kind`, `info` (dict shown in the UI)."""
    kind = "?"

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.entries = []
        self.info = {}
        self.prefix = ""  # where the content lives relative to the game root ("gamedata/")

    def read(self, e: Entry) -> bytes:
        raise NotImplementedError

    def close(self):
        pass


class DiskOverlay(Archive):
    """Loose files of a folder mounted at another place of the game tree (IX-Ray addons: ixr_addons/<addon>/...
    lands in gamedata/...). `files` = [(path inside the tree, file on disk)]; a later pair with the same path wins."""
    kind = "folder"

    def __init__(self, path, files, name=None):
        super().__init__(path)
        if name:
            self.name = name
        self._disk = []
        seen = {}
        for rel, disk in files:
            try:
                size = os.path.getsize(disk)
            except OSError:
                continue
            key = rel.lower()
            if key in seen:
                self._disk[seen[key]] = disk
                self.entries[seen[key]].real = self.entries[seen[key]].packed = size
                continue
            seen[key] = len(self._disk)
            self._disk.append(disk)
            self.entries.append(Entry(rel, len(self._disk) - 1, size, size, None))
        self.info = {"layout": "folder", "files": len(self.entries)}

    def read(self, e):
        with open(self._disk[e.offset], "rb") as f:
            return f.read()


def parse_xray_table(name, size, header, tab):
    """The file table of an X-Ray archive -> (info, prefix, entries). header: text of chunk 0x29A or None;
    tab: (chunk id, raw bytes) of chunk 1. Shared by archives on disk and those read from a solid 7z stream."""
    cid, raw = tab
    low = name.lower()
    order = [parse_game, parse_build, parse_xp, parse_xrp]
    if low.endswith(".xrp"):
        order = [parse_xrp, parse_xp, parse_game, parse_build]
    elif re.search(r"\.xp[0-9a-z]*$", low):
        order = [parse_xp, parse_xrp, parse_game, parse_build]

    def tables(t):
        for fn in order:
            try:
                ent = fn(t, size)
                if ent:
                    return fn.__name__[6:], ent
            except (ArchiveError, ValueError, struct.error, IndexError):
                pass
        return None

    res, enc = None, None
    if cid & COMPRESSED:
        try:
            res = tables(lzhuf.decompress(raw))
        except ValueError:
            res = None
        if not res:
            for kname, ts, es, it in crypt.KEYS:
                try:
                    dec = crypt.decode(raw[:64], ts, es, it)
                    tsize = int.from_bytes(dec[:4], "little")
                    if tsize < 16 or tsize > 64 * len(raw) + 1024:
                        continue
                    res = tables(lzhuf.decompress(crypt.decode(raw, ts, es, it)))
                except ValueError:
                    res = None
                if res:
                    enc = kname
                    break
    else:
        res = tables(raw)
    if not res:
        raise ArchiveError(f"{name}: file table is damaged or encrypted with an unknown key")
    layout, entries = res
    info = {"layout": layout, "encrypted": enc or "", "files": len(entries)}
    prefix = "gamedata/"
    if header:
        info["header"] = header.strip()
        m = re.search(r"entry_point\s*=\s*\"?([^\"\r\n]+)", header)
        if m:
            ep = norm(re.sub(r"^\$fs_root\$", "", m.group(1).strip()))
            if not ep.startswith("$"):
                prefix = ep + "/" if ep else ""
    return info, prefix, entries


class XrayArchive(Archive):
    kind = "xray"

    def __init__(self, path):
        super().__init__(path)
        self.size = os.path.getsize(path)
        st = os.stat(path)
        key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|v3".encode()).hexdigest()
        cpath = os.path.join(cache_dir(), "tables", key + ".pkl")
        try:
            with open(cpath, "rb") as f:
                self.info, self.prefix, rows = pickle.load(f)
            self.entries = [Entry(*r) for r in rows]
        except Exception:  # noqa: BLE001
            self._parse()
            try:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                with open(cpath, "wb") as f:
                    pickle.dump((self.info, self.prefix, [(e.path, e.offset, e.real, e.packed, e.method, e.crc) for e in self.entries]), f, 4)
            except OSError:
                pass
        self._f = None
        self._lock = threading.Lock()

    def _parse(self):
        header, tab = None, None
        with open(self.path, "rb") as f:
            p = 0
            for _ in range(64):
                if p + 8 > self.size:
                    break
                f.seek(p)
                cid, size = struct.unpack("<II", f.read(8))
                if p + 8 + size > self.size:
                    break
                if cid == 0x29A or cid == (0x29A | COMPRESSED):
                    raw = f.read(size)
                    try:
                        header = (lzhuf.decompress(raw) if cid & COMPRESSED else raw).decode("cp1251", "replace")
                    except ValueError:
                        header = None
                elif cid & ~COMPRESSED == 1:
                    tab = (cid, f.read(size))
                    break
                p += 8 + size
        if not tab:
            raise ArchiveError(f"{self.name}: not an X-Ray archive (no file table)")
        self.info, self.prefix, self.entries = parse_xray_table(self.name, self.size, header, tab)

    def read(self, e):
        with self._lock:   # one file handle; unpacking runs outside the lock (texture threads)
            if self._f is None:
                self._f = open(self.path, "rb")
            self._f.seek(e.offset)
            data = self._f.read(e.packed)
        if e.method == "lzo":
            return lzo.decompress(data, e.real)
        if e.method == "lzhuf":
            return lzhuf.decompress(data)
        return data

    def close(self):
        if self._f:
            self._f.close()
            self._f = None


# ------------------------------------------------------------------ containers
class ZipArchive(Archive):
    kind = "zip"

    def __init__(self, path):
        super().__init__(path)
        self._z = zipfile.ZipFile(path)
        for i in self._z.infolist():
            if not i.is_dir():
                name = i.filename
                if not i.flag_bits & 0x800:  # not UTF-8: old Russian archivers used cp866
                    try:
                        name = name.encode("cp437").decode("cp866")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
                self.entries.append(Entry(norm(name), i, i.file_size, i.compress_size, "zip", i.CRC))
        self.info = {"layout": "zip", "files": len(self.entries)}

    def read(self, e):
        return self._z.read(e.offset)

    def close(self):
        self._z.close()


def find_7z():
    for c in ("7z", "7za", "7zz", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        p = shutil.which(c) or (c if os.path.isfile(c) else None)
        if p:
            return p
    return None


def _run(args):
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)


def _unpacked_dir(path):
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:20]
    return os.path.join(cache_dir(), "unpacked", key)


# Sources nobody views here and that take most of the space of the build and prototype archives: a solid block is
# unpacked without them unless the file asked for is one of them
HEAVY_EXT = {".psd", ".mb", ".ma", ".max", ".mud", ".pdb", ".tif", ".tiff", ".avi", ".mov", ".zip", ".7z", ".rar"}


class StopStream(Exception):
    """Raised by a stream sink to end a pass early."""


class _BlockArchive:
    """Solid 7z/rar. Reading a file means decoding its solid block from the start, and a model or a level needs
    hundreds of files. So the first read of a file unpacks its whole block into the cache in one pass (without the
    heavy sources, see HEAVY_EXT); later reads of that block come from disk. A 43 GB archive in 14 blocks is never
    unpacked whole. Archives without block information (or not solid) are unpacked whole on the first read."""

    def _cache(self):
        return _unpacked_dir(self.path)

    def _disk_path(self, e):
        return os.path.join(self._cache(), *e.offset.replace("\\", "/").split("/"))

    def _ensure(self, e):
        with self._xlock:
            p = self._disk_path(e)
            if os.path.isfile(p) and os.path.getsize(p) == e.real:
                return p
            d = self._cache()
            os.makedirs(d, exist_ok=True)
            block = self._block_of.get(e.offset)
            marker = os.path.join(d, f".block-{block}" if block is not None else ".complete")
            if not os.path.isfile(marker):
                group = [x for x in self.entries if self._block_of.get(x.offset) == block] if block is not None else list(self.entries)
                skip = getattr(self, "skip_in_block", ())   # X-Ray archives served by solid.SolidGame
                todo = [x for x in group if x is e or (os.path.splitext(x.path)[1] not in HEAVY_EXT and x.offset not in skip)]
                need = sum(x.real for x in todo)
                if need + (256 << 20) > shutil.disk_usage(d).free:
                    # the block does not fit (Anomaly: 16 GB in one block): this file alone, the pass skips the rest
                    self._check_space(d, e.real)
                    self._extract([e], d, self.name)
                    return p
                self._check_space(d, need)
                label = f"{self.name}: block {block + 1} of {self._nblocks}" if block is not None else self.name
                self._extract(todo, d, label)
                open(marker, "w").close()
            if not os.path.isfile(p):   # a heavy source skipped by the block pass
                self._check_space(d, e.real)
                self._extract([e], d, self.name)
            return p

    def _check_space(self, d, need):
        free = shutil.disk_usage(d).free
        if need + (256 << 20) > free:
            raise ArchiveError(f"{self.name}: unpacking needs {need / 2**30:.1f} GB, only {free / 2**30:.1f} GB free in {d}. "
                               "Choose a cache folder on another drive (button «Cache…»).")

    def read(self, e):
        with open(self._ensure(e), "rb") as f:
            return f.read()

    def block_positions(self):
        """{entry path: (block, offset of the file inside its unpacked block)} - files follow each other in archive
        order inside a block; used for the progress of passes that skip files."""
        pos, acc = {}, {}
        for e in self.entries:
            b = self._block_of.get(e.offset)
            if b is None:
                continue
            pos[e.offset] = (b, acc.get(b, 0))
            acc[b] = acc.get(b, 0) + e.real
        return pos

    def stream(self, entries, sink):
        """Decode the solid block(s) once and hand the listed files over piece by piece, in archive order:
        sink(entry, bytes) - nothing is written to disk. sink may raise StopStream to end the pass."""
        raise NotImplementedError


class SevenZipCli(_BlockArchive, Archive):
    """7z, rar, self-extracting .exe and anything else 7-Zip opens, through the 7z executable."""
    kind = "7z"

    def __init__(self, path, exe=None):
        super().__init__(path)
        self._exe = exe or find_7z()
        if not self._exe:
            raise ArchiveError("7-Zip (7z.exe) not found")
        r = _run([self._exe, "l", "-slt", "-sccUTF-8", "-p", path])
        if r.returncode > 1:
            raise ArchiveError(f"{self.name}: {r.stderr.decode('utf-8', 'replace').strip() or '7z error'}")
        text = r.stdout.decode("utf-8", "replace").replace("\r", "")
        head, _, body = text.partition("----------\n")
        solid = "Solid = +" in head
        self._block_of = {}
        for block in body.split("\n\n"):
            d = dict(l.split(" = ", 1) for l in block.split("\n") if " = " in l)
            if "Path" not in d or d.get("Folder") == "+" or d.get("Attributes", "").startswith("D"):
                continue
            self.entries.append(Entry(norm(d["Path"]), d["Path"], int(d.get("Size") or 0), int(d.get("Packed Size") or 0), "7z"))
            if solid and (d.get("Block") or "").isdigit():
                self._block_of[d["Path"]] = int(d["Block"])
        self._nblocks = len(set(self._block_of.values()))
        self.info = {"layout": os.path.splitext(path)[1].lstrip(".").lower() or "7z", "files": len(self.entries),
                     "blocks": self._nblocks}
        self._xlock = threading.Lock()
        self._solid = solid

    def read(self, e):
        if not self._solid:   # every file packed on its own: read it straight away
            r = _run([self._exe, "e", "-so", "-p", self.path, e.offset])
            if r.returncode > 1:
                raise ArchiveError(r.stderr.decode("utf-8", "replace").strip() or "7z error")
            return r.stdout
        return _BlockArchive.read(self, e)

    def stream(self, entries, sink):
        idx = {e.offset: i for i, e in enumerate(self.entries)}
        todo = sorted((e for e in entries if e.real > 0), key=lambda e: idx.get(e.offset, 0))
        if not todo:
            return
        lst = os.path.join(tempfile.gettempdir(), f"suu_{os.getpid()}_{threading.get_ident()}_s.lst")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(x.offset for x in todo))
        flags = 0x08000000 if os.name == "nt" else 0
        pr = subprocess.Popen([self._exe, "e", "-so", "-y", "-p", "-scsUTF-8", self.path, "@" + lst],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
        try:
            # 7z writes the listed files one after another in archive order; their sizes split the stream
            for e in todo:
                left = e.real
                while left:
                    ch = pr.stdout.read(min(left, 1 << 20))
                    if not ch:
                        raise ArchiveError(f"{self.name}: 7z stopped inside {e.path}")
                    left -= len(ch)
                    sink(e, ch)
        except StopStream:
            pass
        finally:
            try:
                pr.kill()
            except OSError:
                pass
            pr.wait()
            try:
                os.remove(lst)
            except OSError:
                pass

    def _extract(self, entries, dest, label):
        """One 7z pass over the listed files, its progress (-bsp1) goes to ACTIVITY."""
        lst = os.path.join(tempfile.gettempdir(), f"suu_{os.getpid()}_{threading.get_ident()}.lst")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(x.offset for x in entries))
        flags = 0x08000000 if os.name == "nt" else 0
        ACTIVITY.update(text=label, pct=0)
        try:
            pr = subprocess.Popen([self._exe, "x", "-y", "-p", "-bsp1", "-bso0", "-scsUTF-8", "-o" + dest, self.path, "@" + lst],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
            buf = b""
            while True:
                ch = pr.stdout.read(64)
                if not ch:
                    break
                buf = (buf + ch)[-256:]
                m = re.findall(rb"(\d+)%", buf)
                if m:
                    ACTIVITY["pct"] = int(m[-1])
            err = pr.stderr.read()
            if pr.wait() > 1:
                raise ArchiveError(err.decode("utf-8", "replace").strip() or "7z error")
        finally:
            ACTIVITY.update(text="", pct=-1)
            try:
                os.remove(lst)
            except OSError:
                pass

    def extract_many(self, entries, dest):
        """Solid archives: one pass for many files (much faster than file by file)."""
        lst = os.path.join(tempfile.gettempdir(), f"suu_{os.getpid()}.lst")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(e.offset for e in entries))
        r = _run([self._exe, "x", "-y", "-p", "-scsUTF-8", "-o" + dest, self.path, "@" + lst])
        os.remove(lst)
        if r.returncode > 1:
            raise ArchiveError(r.stderr.decode("utf-8", "replace").strip() or "7z error")


class Py7zArchive(_BlockArchive, Archive):
    kind = "7z"

    def __init__(self, path):
        super().__init__(path)
        import py7zr
        self._py7zr = py7zr
        self._block_of, order = {}, []
        with py7zr.SevenZipFile(path) as z:
            for f in z.files:
                if f.is_directory:
                    continue
                self.entries.append(Entry(norm(f.filename), f.filename, f.uncompressed, f.compressed or 0, "7z"))
                if not f.emptystream and f.folder is not None:
                    if id(f.folder) not in order:
                        order.append(id(f.folder))
                    self._block_of[f.filename] = order.index(id(f.folder))
        self._nblocks = len(order)
        self.info = {"layout": "7z", "files": len(self.entries), "blocks": self._nblocks}
        self._xlock = threading.Lock()

    def extract_many(self, entries, dest):
        """Unpacking a selection: one pass straight into the destination (no copy through the cache)."""
        self._extract(entries, dest, self.name)

    def stream(self, entries, sink):
        py7zr = self._py7zr
        by = {e.offset: e for e in entries if e.real > 0}
        if not by:
            return

        class Out(py7zr.Py7zIO):
            def __init__(self, name):
                self.e = by.get(name)
                self.n = 0

            def write(self, b):
                if self.e is not None and b:
                    sink(self.e, bytes(b))
                self.n += len(b)
                return len(b)

            def read(self, size=None):
                return b""

            def seek(self, offset, whence=0):
                return 0

            def flush(self):
                pass

            def size(self):
                return self.n

        class Factory(py7zr.WriterFactory):
            def create(self, filename):
                return Out(filename)
        try:
            with py7zr.SevenZipFile(self.path) as z:
                z.extract(targets=list(by), factory=Factory())
        except StopStream:
            pass
        except py7zr.exceptions.UnsupportedCompressionMethodError as e:
            raise ArchiveError(f"{self.name}: this archive needs 7-Zip (7z.exe) installed: {e}") from None

    def _extract(self, entries, dest, label):
        ACTIVITY.update(text=label, pct=-1)
        try:
            with self._py7zr.SevenZipFile(self.path) as z:
                z.extract(path=dest, targets=[x.offset for x in entries])
        except self._py7zr.exceptions.UnsupportedCompressionMethodError as e:
            raise ArchiveError(f"{self.name}: this archive needs 7-Zip (7z.exe) installed: {e}") from None
        finally:
            ACTIVITY.update(text="", pct=-1)


class RarArchive(Archive):
    kind = "rar"

    def __init__(self, path):
        super().__init__(path)
        import rarfile
        self._r = rarfile.RarFile(path)
        for i in self._r.infolist():
            if not i.is_dir():
                self.entries.append(Entry(norm(i.filename), i.filename, i.file_size, i.compress_size, "rar", i.CRC))
        self.info = {"layout": "rar", "files": len(self.entries)}

    def read(self, e):
        return self._r.read(e.offset)


def open_archive(path) -> Archive:
    """Open by content first (zip signature), then by name; X-Ray archives by their chunk chain."""
    low = path.lower()
    from . import plugin_api
    for pl in plugin_api.plugins():          # another game's archive file
        arc = pl.open_archive(path)
        if arc is not None:
            return arc
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic[:4] == b"PK\x03\x04" or (low.endswith((".zip", ".pk3", ".pk4")) and zipfile.is_zipfile(path)):
        return ZipArchive(path)
    is7 = magic[:6] == b"7z\xbc\xaf\x27\x1c"
    israr = magic[:4] == b"Rar!"
    if is7 or israr or low.endswith((".7z", ".rar", ".001")) or (low.endswith(".exe") and not is_xray_name(low)):
        errors = []
        if find_7z():
            try:
                return SevenZipCli(path)
            except ArchiveError as e:
                errors.append(str(e))
        try:
            return Py7zArchive(path) if is7 or low.endswith(".7z") else RarArchive(path)
        except ImportError:
            errors.append("install 7-Zip, or: pip install py7zr rarfile")
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
        raise ArchiveError(f"{os.path.basename(path)}: " + "; ".join(errors))
    return XrayArchive(path)
