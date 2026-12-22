"""Zen packages of UE5 IoStore containers (ExportBundleData chunks, UE 5.3+ layout as in S.T.A.L.K.E.R. 2): summary,
name batch, bulk data map, import map (FPackageObjectIndex), export map (72-byte entries); export data follows the
header at CookedSerialOffset. Script imports resolve through the global ScriptObjects chunk. A port of gmvjs
@gmvjs/unreal5 zen.ts."""
import struct

NULL_INDEX = 0xFFFFFFFFFFFFFFFF


class ZenError(ValueError):
    pass


def index_type(i):
    return i >> 62


def read_name_batch(u, p):
    """-> (names, end)"""
    n = struct.unpack_from("<I", u, p)[0]
    if n == 0:
        return [], p + 4
    nbytes = struct.unpack_from("<I", u, p + 4)[0]
    p += 16 + n * 8
    heads = p
    s = p + n * 2
    end = s + nbytes
    names = []
    for i in range(n):
        h = (u[heads + i * 2] << 8) | u[heads + i * 2 + 1]
        ln = h & 0x7FFF
        if h & 0x8000:
            if (s - heads) & 1:
                s += 1
            names.append(bytes(u[s:s + ln * 2]).decode("utf-16-le", "replace"))
            s += ln * 2
        else:
            names.append(bytes(u[s:s + ln]).decode("latin1"))
            s += ln
    return names, end


class ScriptObjects:
    """the global ScriptObjects chunk: native classes, structs, enums, CDOs by FPackageObjectIndex"""

    def __init__(self, u):
        names, end = read_name_batch(u, 0)
        n = struct.unpack_from("<i", u, end)[0]
        self.by_index = {}
        p = end + 4
        for _ in range(n):
            ni, num, idx, outer, cdo = struct.unpack_from("<IIQQQ", u, p)
            name = names[ni & 0x3FFFFFFF] if (ni & 0x3FFFFFFF) < len(names) else "?"
            if num:
                name += f"_{num - 1}"
            self.by_index[idx] = (name, outer, cdo)
            p += 32

    def name(self, i):
        o = self.by_index.get(i)
        return o[0] if o else None

    def path(self, i, depth=0):
        o = self.by_index.get(i)
        if not o or depth > 16:
            return None
        outer = self.path(o[1], depth + 1) if o[1] != NULL_INDEX else None
        return f"{outer}.{o[0]}" if outer else o[0]


class Export:
    __slots__ = ("index", "name", "outer", "class_index", "super_index", "template_index", "public_hash", "flags",
                 "offset", "size")


class Package:
    pass


def parse(u):
    """ExportBundleData chunk bytes -> Package"""
    u = bytes(u)
    if len(u) < 0x38:
        raise ZenError("пакет UE5: слишком короткий")
    has_ver, header_size, name_idx, name_num, flags = struct.unpack_from("<5I", u, 0)
    if has_ver:
        raise ZenError("пакет UE5: пакет с версиями (не cooked)")
    if header_size > len(u):
        raise ZenError("пакет UE5: размер заголовка")
    hashes_off, import_off, export_off, bundle_off = struct.unpack_from("<4i", u, 0x18)
    imported_names_off = struct.unpack_from("<i", u, 0x30)[0]
    names, end = read_name_batch(u, 0x34)

    def nm(i, n):
        i &= 0x3FFFFFFF
        if i >= len(names):
            raise ZenError(f"пакет UE5: имя {i}")
        return names[i] + (f"_{n - 1}" if n else "")
    pk = Package()
    pk.bytes = u
    pk.names = names
    pk.flags = flags
    pk.name = nm(name_idx, name_num)
    p = end
    pad = struct.unpack_from("<Q", u, p)[0]
    p += 8 + pad
    map_size = struct.unpack_from("<q", u, p)[0]
    p += 8
    pk.bulk = [struct.unpack_from("<qqqI", u, q) for q in range(p, p + map_size, 32)]     # offset, dup, size, flags
    pk.imported_hashes = list(struct.unpack_from(f"<{(import_off - hashes_off) // 8}Q", u, hashes_off))
    pk.imports = list(struct.unpack_from(f"<{(export_off - import_off) // 8}Q", u, import_off))
    pk.exports = []
    q, i = export_off, 0
    while q + 72 <= bundle_off:
        cooked, size, ni, nn, outer, cls, sup, tmpl, phash, fl = struct.unpack_from("<QQIIQQQQQI", u, q)
        e = Export()
        e.index, e.name, e.outer, e.class_index, e.super_index, e.template_index = i, nm(ni, nn), outer, cls, sup, tmpl
        e.public_hash, e.flags, e.offset, e.size = phash, fl, header_size + cooked, size
        if e.offset + e.size > len(u):
            raise ZenError(f"пакет UE5: экспорт {e.name} за концом пакета")
        pk.exports.append(e)
        q += 72
        i += 1
    pk.imported_packages = []
    if 0 < imported_names_off < header_size:
        bn, bend = read_name_batch(u, imported_names_off)
        for k, n in enumerate(bn):
            q = bend + k * 4
            num = struct.unpack_from("<i", u, q)[0] if q + 4 <= header_size else 0
            pk.imported_packages.append(f"{n}_{num - 1}" if num > 0 else n)
    return pk


def resolve_index(pk, v, so):
    """an FPackageObjectIndex of the import kinds -> ("script", "/Script/Engine.Texture2D") | ("package", name, hash) | None"""
    if v == NULL_INDEX:
        return None
    t = index_type(v)
    if t == 1:
        path = so.path(v) if so else None
        return ("script", path) if path else None
    if t == 2:
        lo, hi = v & 0xFFFFFFFF, (v >> 32) & 0x3FFFFFFF
        if hi < len(pk.imported_packages) and lo < len(pk.imported_hashes):
            return ("package", pk.imported_packages[hi], pk.imported_hashes[lo])
    return None


def resolve_import(pk, i, so):
    return resolve_index(pk, pk.imports[i], so) if 0 <= i < len(pk.imports) else None
