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
XRAY_RE = re.compile(r"\.(x?db[0-9a-z_]{0,12}|xrp|xp[0-9a-z]{0,2})$", re.I)
CONTAINER_RE = re.compile(r"\.(zip|7z|rar|pk3|pk4|001)$", re.I)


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
    return is_xray_name(name) or is_container_name(name)


def cache_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "StalkerUltimateUnpacker")
    os.makedirs(d, exist_ok=True)
    return d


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
        cid, raw = tab
        low = self.name.lower()
        order = [parse_game, parse_build, parse_xp, parse_xrp]
        if low.endswith(".xrp"):
            order = [parse_xrp, parse_xp, parse_game, parse_build]
        elif re.search(r"\.xp[0-9a-z]*$", low):
            order = [parse_xp, parse_xrp, parse_game, parse_build]

        def tables(t):
            for fn in order:
                try:
                    ent = fn(t, self.size)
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
                        size = int.from_bytes(dec[:4], "little")
                        if size < 16 or size > 64 * len(raw) + 1024:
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
            raise ArchiveError(f"{self.name}: file table is damaged or encrypted with an unknown key")
        layout, self.entries = res
        self.info = {"layout": layout, "encrypted": enc or "", "files": len(self.entries)}
        self.prefix = "gamedata/"
        if header:
            self.info["header"] = header.strip()
            m = re.search(r"entry_point\s*=\s*\"?([^\"\r\n]+)", header)
            if m:
                ep = norm(re.sub(r"^\$fs_root\$", "", m.group(1).strip()))
                if not ep.startswith("$"):
                    self.prefix = ep + "/" if ep else ""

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


class _WholeArchive:
    """Solid 7z/rar: reading one file means unpacking the block from its start, and a level needs hundreds of files.
    So the first read unpacks the whole archive into the cache in one pass; later reads come from disk."""

    def _whole(self):
        with self._xlock:
            d = _unpacked_dir(self.path)
            if not os.path.isfile(os.path.join(d, ".complete")):
                shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)
                self._extract_all(d)
                open(os.path.join(d, ".complete"), "w").close()
            return d

    def read(self, e):
        p = os.path.join(self._whole(), *e.offset.replace("\\", "/").split("/"))
        with open(p, "rb") as f:
            return f.read()


class SevenZipCli(_WholeArchive, Archive):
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
        body = text.split("----------\n", 1)[-1]
        for block in body.split("\n\n"):
            d = dict(l.split(" = ", 1) for l in block.split("\n") if " = " in l)
            if "Path" not in d or d.get("Folder") == "+" or d.get("Attributes", "").startswith("D"):
                continue
            self.entries.append(Entry(norm(d["Path"]), d["Path"], int(d.get("Size") or 0), int(d.get("Packed Size") or 0), "7z"))
        self.info = {"layout": os.path.splitext(path)[1].lstrip(".").lower() or "7z", "files": len(self.entries)}
        self._xlock = threading.Lock()

    def _extract_all(self, dest):
        r = _run([self._exe, "x", "-y", "-p", "-scsUTF-8", "-o" + dest, self.path])
        if r.returncode > 1:
            raise ArchiveError(r.stderr.decode("utf-8", "replace").strip() or "7z error")

    def extract_many(self, entries, dest):
        """Solid archives: one pass for many files (much faster than file by file)."""
        lst = os.path.join(tempfile.gettempdir(), f"suu_{os.getpid()}.lst")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(e.offset for e in entries))
        r = _run([self._exe, "x", "-y", "-p", "-scsUTF-8", "-o" + dest, self.path, "@" + lst])
        os.remove(lst)
        if r.returncode > 1:
            raise ArchiveError(r.stderr.decode("utf-8", "replace").strip() or "7z error")


class Py7zArchive(_WholeArchive, Archive):
    kind = "7z"

    def __init__(self, path):
        super().__init__(path)
        import py7zr
        self._py7zr = py7zr
        with py7zr.SevenZipFile(path) as z:
            for i in z.list():
                if not i.is_directory:
                    self.entries.append(Entry(norm(i.filename), i.filename, i.uncompressed, i.compressed or 0, "7z"))
        self.info = {"layout": "7z", "files": len(self.entries)}
        self._xlock = threading.Lock()

    def _extract_all(self, dest):
        try:
            with self._py7zr.SevenZipFile(self.path) as z:
                z.extractall(dest)
        except self._py7zr.exceptions.UnsupportedCompressionMethodError as e:
            raise ArchiveError(f"{self.name}: this archive needs 7-Zip (7z.exe) installed: {e}") from None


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
