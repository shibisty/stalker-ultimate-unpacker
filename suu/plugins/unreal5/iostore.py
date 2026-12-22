"""IoStore containers of Unreal Engine 5 (.utoc table + .ucas data; versions 3..8): chunk ids, offsets in the
uncompressed stream, compression blocks (Oodle, zlib), the directory index with file names, chunk hashes
(BLAKE3-160), the container header (package ids and their imports). Encrypted containers are not read. A port of
gmvjs @gmvjs/unreal5 iostore.ts / archive.ts."""
import os
import re
import struct
import threading
import zlib

MAGIC = b"-==--==--==--==-"
EXPORT_BUNDLE, BULK, OPTIONAL_BULK, MEMMAP_BULK, SCRIPT_OBJECTS, CONTAINER_HEADER = 1, 2, 3, 4, 5, 6
FLAG_COMPRESSED, FLAG_ENCRYPTED, FLAG_INDEXED = 1, 2, 8
NONE = 0xFFFFFFFF


class IoStoreError(ValueError):
    pass


def _fstring(b, p):
    n = struct.unpack_from("<i", b, p)[0]
    p += 4
    if n == 0:
        return "", p
    if n > 0:
        return bytes(b[p:p + n - 1]).decode("latin1"), p + n
    m = -n
    return bytes(b[p:p + (m - 1) * 2]).decode("utf-16-le", "replace"), p + m * 2


class Chunk:
    __slots__ = ("id", "type", "offset", "size", "path")

    def __init__(self, cid, offset, size):
        self.id, self.type, self.offset, self.size, self.path = cid, cid[11], offset, size, ""


class Utoc:
    pass


def is_utoc(head):
    return bytes(head[:16]) == MAGIC


def parse_utoc(b):
    b = memoryview(b)
    if not is_utoc(b):
        raise IoStoreError("IoStore: не .utoc")
    t = Utoc()
    t.version = b[16]
    hdr, ec, cbec, cbes, mnc, mnl, t.block_size, dis = struct.unpack_from("<8I", b, 20)
    t.partition_count = max(1, struct.unpack_from("<I", b, 52)[0]) if t.version >= 4 else 1
    t.container_id = struct.unpack_from("<Q", b, 56)[0]
    t.flags = b[80]
    seeds = struct.unpack_from("<I", b, 84)[0] if t.version >= 5 else 0
    t.partition_size = struct.unpack_from("<Q", b, 88)[0] if t.version >= 4 else 0
    no_hash = struct.unpack_from("<I", b, 96)[0] if t.version >= 6 else 0
    if cbes != 12:
        raise IoStoreError(f"IoStore: размер записи блока {cbes}")
    if t.flags & FLAG_ENCRYPTED:
        raise IoStoreError("IoStore: контейнер зашифрован (нужен AES-ключ игры)")
    p = hdr
    ids = [bytes(b[p + i * 12:p + i * 12 + 12]) for i in range(ec)]
    p += ec * 12
    t.chunks = []
    for i in range(ec):
        o = p + i * 10
        off = int.from_bytes(b[o:o + 5], "big")
        size = int.from_bytes(b[o + 5:o + 10], "big")
        t.chunks.append(Chunk(ids[i], off, size))
    p += ec * 10 + seeds * 4 + no_hash * 4
    raw = bytes(b[p:p + cbec * 12])
    t.blocks = [(int.from_bytes(raw[k:k + 5], "little"), int.from_bytes(raw[k + 5:k + 8], "little"),
                 int.from_bytes(raw[k + 8:k + 11], "little"), raw[k + 11]) for k in range(0, cbec * 12, 12)]
    p += cbec * 12
    t.methods = ["None"]
    for i in range(mnc):
        s = bytes(b[p:p + mnl])
        t.methods.append(s.split(b"\0", 1)[0].decode("latin1"))
        p += mnl
    t.mount_point = ""
    if t.flags & FLAG_INDEXED and dis > 0:
        t.mount_point = _directory_index(b[p:p + dis], t.chunks)
    p += dis
    t.hashes = None
    meta = (len(b) - p) // ec if ec else 0
    if meta in (24, 33) and ec:
        t.hashes = [bytes(b[p + i * meta:p + i * meta + 20]) for i in range(ec)]
    return t


def _directory_index(b, chunks):
    p = 0
    mount, p = _fstring(b, p)
    nd = struct.unpack_from("<I", b, p)[0]
    p += 4
    dirs = struct.unpack_from(f"<{nd * 4}I", b, p)
    p += nd * 16
    nf = struct.unpack_from("<I", b, p)[0]
    p += 4
    files = struct.unpack_from(f"<{nf * 3}I", b, p)
    p += nf * 12
    ns = struct.unpack_from("<I", b, p)[0]
    p += 4
    names = []
    for _ in range(ns):
        s, p = _fstring(b, p)
        names.append(s)
    root = re.sub(r"^(\.\./)+", "", mount)
    stack = [(0, root)] if nd else []
    while stack:
        d, prefix = stack.pop()
        while d != NONE:
            ni = dirs[d * 4]
            path = prefix if ni == NONE else prefix + names[ni] + "/"
            f = dirs[d * 4 + 3]
            while f != NONE:
                ci = files[f * 3 + 2]
                if ci < len(chunks):
                    chunks[ci].path = path + names[files[f * 3]]
                f = files[f * 3 + 1]
            child = dirs[d * 4 + 1]
            if child != NONE:
                stack.append((child, path))
            d = dirs[d * 4 + 2]
    return mount


def _align16(n):
    return (n + 15) & ~15


def decompress(method, src, size):
    if method == "Oodle":
        from .kraken import decompress as k
        return k(src, size)
    if method.lower() == "zlib":
        return zlib.decompress(bytes(src))[:size]
    raise IoStoreError(f"IoStore: нет распаковщика {method}")


class IoStoreReader:
    """reads chunks of a container: the .utoc parsed, .ucas partitions opened on demand"""

    def __init__(self, utoc_path, toc=None):
        self.path = utoc_path
        with open(utoc_path, "rb") as f:
            data = f.read()
        self.toc = toc or parse_utoc(data)
        base = utoc_path[:-5]
        self.parts = []
        for i in range(self.toc.partition_count):
            p = f"{base}{'_s%d' % i if i else ''}.ucas"
            if not os.path.isfile(p):
                raise IoStoreError(f"IoStore: рядом с {os.path.basename(utoc_path)} нет {os.path.basename(p)}")
            self.parts.append(p)
        self._files = {}
        self._lock = threading.Lock()
        self._by_id = None

    def close(self):
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()

    def index(self, cid):
        if self._by_id is None:
            self._by_id = {c.id: i for i, c in enumerate(self.toc.chunks)}
        return self._by_id.get(bytes(cid), -1)

    def _read_part(self, part, off, n):
        with self._lock:
            f = self._files.get(part)
            if f is None:
                f = self._files[part] = open(self.parts[part], "rb")
            f.seek(off)
            return f.read(n)

    def read(self, i, verify=False):
        c = self.toc.chunks[i]
        data = self.read_range(i, 0, c.size)
        if verify and self.toc.hashes:
            from .blake3 import blake3
            if blake3(data, 20) != self.toc.hashes[i]:
                raise IoStoreError(f"IoStore: хеш чанка {i} не совпал")
        return data

    def read_range(self, i, start_in, size):
        t = self.toc
        c = t.chunks[i]
        if start_in < 0 or size < 0 or start_in + size > c.size:
            raise IoStoreError(f"IoStore: диапазон {start_in}+{size} вне чанка {i} ({c.size})")
        if size == 0:
            return b""
        bs = t.block_size
        start = c.offset + start_in
        first, last = start // bs, (start + size - 1) // bs
        psize = t.partition_size or 0

        def part_of(k):
            return t.blocks[k][0] // psize if psize else 0
        out = bytearray()
        k = first
        while k <= last:
            part = part_of(k)
            j = k
            while j < last and part_of(j + 1) == part and t.blocks[j + 1][0] == t.blocks[j][0] + _align16(t.blocks[j][1]):
                j += 1
            b0 = t.blocks[k][0]
            b1 = t.blocks[j][0] + _align16(t.blocks[j][1])
            raw = self._read_part(part, b0 - part * psize, b1 - b0)
            for q in range(k, j + 1):
                off, comp, usize, method = t.blocks[q]
                src = raw[off - b0:off - b0 + comp]
                if method == 0:
                    out += src[:usize]
                else:
                    out += decompress(t.methods[method], src, usize)
            k = j + 1
        skip = start - first * bs
        return bytes(out[skip:skip + size])


def parse_container_header(b):
    """FIoContainerHeader (versions 0..7) -> (version, [package id], [[imported package id]])"""
    p = 0
    sig, version = struct.unpack_from("<II", b, 0)
    if sig != 0x496F436E:
        raise IoStoreError(f"IoStore: подпись заголовка контейнера {sig:x}")
    if version > 7:
        raise IoStoreError(f"IoStore: версия заголовка контейнера {version}")
    p = 16
    if version < 2:
        p += 4
    n = struct.unpack_from("<I", b, p)[0]
    p += 4
    if version >= 7:
        p += 4                      # package store size
    if n > 10_000_000 or p + n * 8 > len(b):
        raise IoStoreError(f"IoStore: пакетов {n}")
    ids = list(struct.unpack_from(f"<{n}Q", b, p))
    p += n * 8
    if version < 7:
        p += 4
    entry = 16 if version >= 3 else 24
    imports = []
    for i in range(n):
        v = p + i * entry + (0 if version >= 3 else 8)
        cnt, off = struct.unpack_from("<II", b, v)
        lst = list(struct.unpack_from(f"<{cnt}Q", b, v + off)) if cnt and v + off + cnt * 8 <= len(b) else []
        imports.append(lst)
    return version, ids, imports


def package_name_of(path):
    """Stalker2/Content/X.uasset -> /Game/X; Engine/Content/... -> /Engine/...; .../Plugins/<P>/Content/... -> /<P>/..."""
    p = re.sub(r"\.(uasset|umap|ubulk|uptnl|m\.ubulk|uexp)$", "", path, flags=re.I)
    m = re.search(r"(?:^|/)plugins/(?:.*/)?([^/]+)/content/(.+)$", p, re.I)
    if m:
        return f"/{m.group(1)}/{m.group(2)}"
    m = re.match(r"^([^/]+)/content/(.+)$", p, re.I)
    if not m:
        return None
    return f"/Engine/{m.group(2)}" if m.group(1).lower() == "engine" else f"/Game/{m.group(2)}"
