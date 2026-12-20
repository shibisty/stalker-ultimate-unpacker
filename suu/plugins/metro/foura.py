"""4A Engine (Metro) archives, ported from gmvjs `@gmvjs/4a` (vfs.ts, quicklz.ts).

Metro 2033 (2010): content.vfi (index) + content.vfs0, textures.vfs0/1, sounds*.vfs0, videos.vfs0 (data). The index is
a chunk chain [u32 id, u32 size]: -1 = header (GUID), 0..N = one data file each. Inside: 0 = the .vfs name and size,
1 = file records [u32 key (low byte XORs the name), offset, size, compressed size, name length, name, 0].
Compressed files are QuickLZ 1.5 level 3 block chains. Steam patches content.upk0..3: u32 0, u32 index offset, the
files, then the index (chunk 1 as above, full names "content\\...") - they replace and add files.

Last Light (2013) and the Redux games (2014): content.vfx (+ patch.vfx0) over contentNN.vfsM packages.
Header: u32 version 1, u32 compression, GUID, u32 packages, u32 entries, u32 duplicates. Packages: name [Redux: u32
count + level names], u32 size. Entries (entry 0 = the root folder): folder u16 flags (0x10 LL / 0x08 Redux), u16
children, u32 first child; file u16 0, u16 package, u32 offset, size, compressed size; then u8 length, u8 XOR key,
name ^ key, 0. Last Light compresses with QuickLZ, Redux with LZ4 blocks [u32 block size with this header, u32 unpacked
size] that refer back into earlier blocks.

Paths come without the leading "content\\": maps/l00_intro/level, meshes/..., textures/...
"""
import os
import struct

from ...core.archive import Archive, ArchiveError, Entry

GAMES = {"metro2033": "Metro 2033", "metro2033_redux": "Metro 2033 Redux", "metro_ll": "Metro: Last Light",
         "metro_ll_redux": "Metro: Last Light Redux"}


def _native():
    from ...core.fast import native
    return native if native is not None and hasattr(native, "quicklz") else None


# ---------------------------------------------------------------- decompression (Python twins of native_rs/foura.rs)
_BITLUT = [4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0]


def _r32(s, o):
    return int.from_bytes(s[o:o + 4].ljust(4, b"\0"), "little")


def _qlz_header(s, p):
    if s[p] & 2:
        return 9, _r32(s, p + 1), _r32(s, p + 5)
    return 3, s[p + 1], s[p + 2]


def _qlz_block(s, p, out, op):
    f = s[p]
    hl, csize, dsize = _qlz_header(s, p)
    if not f & 1:
        out[op:op + dsize] = s[p + hl:p + hl + dsize]
        return dsize
    if (f >> 2) & 3 != 3:
        raise ArchiveError(f"QuickLZ: level {(f >> 2) & 3} (3 expected)")
    end, start, last = p + csize, op, op + dsize - 1
    lms = last - 10
    si, d, cword = p + hl, op, 1
    while True:
        if cword == 1:
            cword = _r32(s, si)
            si += 4
        if cword & 1:
            fetch = _r32(s, si)
            cword >>= 1
            if fetch & 3 == 0:
                off, ln = (fetch & 0xff) >> 2, 3
                si += 1
            elif fetch & 2 == 0:
                off, ln = (fetch & 0xffff) >> 2, 3
                si += 2
            elif fetch & 1 == 0:
                off, ln = (fetch & 0xffff) >> 6, ((fetch >> 2) & 15) + 3
                si += 2
            elif fetch & 127 != 3:
                off, ln = (fetch >> 7) & 0x1ffff, ((fetch >> 2) & 0x1f) + 2
                si += 3
            else:
                off, ln = fetch >> 15, ((fetch >> 7) & 255) + 3
                si += 4
            fr = d - off
            if off == 0 or fr < start:
                raise ArchiveError("QuickLZ: bad reference")
            for k in range(ln):
                out[d + k] = out[fr + k]
            d += ln
        elif d < lms:
            n = _BITLUT[cword & 0xf]
            out[d:d + n] = s[si:si + n]
            cword >>= n
            d += n
            si += n
        else:
            while d <= last:
                if cword == 1:
                    si += 4
                    cword = 0x80000000
                out[d] = s[si]
                d += 1
                si += 1
                cword >>= 1
            return dsize
        if si > end + 4:
            raise ArchiveError("QuickLZ: broken stream")


def quicklz(src, size):
    """A chain of QuickLZ-3 blocks -> size bytes"""
    nat = _native()
    if nat is not None:
        try:
            return nat.quicklz(bytes(src), int(size))
        except ValueError as e:
            raise ArchiveError(str(e)) from None
    s, out, p, op = bytes(src), bytearray(size), 0, 0
    while op < size and p < len(s):
        _hl, csize, _d = _qlz_header(s, p)
        op += _qlz_block(s, p, out, op)
        if not csize:
            break
        p += csize
    if op != size:
        raise ArchiveError(f"QuickLZ: {op} of {size} bytes")
    return bytes(out)


def lz4_chain(src, size):
    """Redux: LZ4 blocks with one shared history -> size bytes"""
    nat = _native()
    if nat is not None:
        try:
            return nat.lz4_chain(bytes(src), int(size))
        except ValueError as e:
            raise ArchiveError(str(e)) from None
    s, out, p, o = bytes(src), bytearray(size), 0, 0
    while p + 8 <= len(s) and o < size:
        bs, us = _r32(s, p), _r32(s, p + 4)
        if bs < 8 or p + bs > len(s) or o + us > size:
            raise ArchiveError("LZ4 (Redux): broken block")
        q, b, d = p + 8, p + bs, o
        while q < b:
            tok = s[q]
            q += 1
            lit = tok >> 4
            if lit == 15:
                while True:
                    x = s[q]
                    q += 1
                    lit += x
                    if x != 255:
                        break
            out[d:d + lit] = s[q:q + lit]
            q += lit
            d += lit
            if q >= b:
                break
            off = s[q] | s[q + 1] << 8
            q += 2
            ml = (tok & 15) + 4
            if tok & 15 == 15:
                while True:
                    x = s[q]
                    q += 1
                    ml += x
                    if x != 255:
                        break
            if off == 0 or off > d:
                raise ArchiveError("LZ4 (Redux): bad match")
            for k in range(ml):
                out[d + k] = out[d - off + k]
            d += ml
        if d != o + us:
            raise ArchiveError("LZ4 (Redux): block size differs")
        o, p = d, p + bs
    if o != size:
        raise ArchiveError("LZ4 (Redux): data cut")
    return bytes(out)


# ---------------------------------------------------------------- indexes
def _norm(path):
    p = path.replace("\\", "/").lstrip("/")
    return p[len("content/"):] if p.lower().startswith("content/") else p


def _xname(u, a, n, key):
    return bytes(b ^ key for b in u[a:a + n]).split(b"\0")[0].decode("cp1251", "replace")


def parse_vfi(u):
    """content.vfi -> [(vfs name, [(path, offset, size, packed)])]"""
    out, p = [], 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        body, p = p + 8, p + 8 + size
        if cid == 0xFFFFFFFF:
            continue
        vfs, files, q = "", [], body
        while q + 8 <= body + size:
            sid, ss = struct.unpack_from("<II", u, q)
            b, q = q + 8, q + 8 + ss
            if sid == 0:
                vfs = u[b:b + ss - 4].split(b"\0")[0].decode("cp1251", "replace")
            elif sid == 1:
                r = b
                while r + 20 <= b + ss:
                    key = u[r]
                    off, fsize, packed, nl = struct.unpack_from("<IIII", u, r + 4)
                    files.append((_xname(u, r + 20, max(0, nl - 1), key), off, fsize, packed))
                    r += 20 + nl
        out.append((vfs, files))
    return out


def parse_upk_index(tail):
    """the index at the end of a content.upkN (from its offset) -> [(path, offset, size, packed)]"""
    files, q = [], 8
    while q + 8 <= len(tail):
        cid, ss = struct.unpack_from("<II", tail, q)
        b = q + 8
        if b + ss > len(tail):
            break
        q = b + ss
        if cid != 1:
            continue
        r = b
        while r + 20 <= b + ss:
            key = tail[r]
            off, size, packed, nl = struct.unpack_from("<IIII", tail, r + 4)
            if r + 20 + nl > b + ss:
                break
            files.append((_xname(tail, r + 20, max(0, nl - 1), key), off, size, packed))
            r += 20 + nl
    return files


def parse_vfx(u):
    """content.vfx / patch.vfx0 -> (redux, [(package name, [levels], size)], [(path, package, offset, size, packed)])"""
    if len(u) < 36 or struct.unpack_from("<I", u, 0)[0] != 1:
        raise ArchiveError(".vfx: unknown index version")
    npk, nent, ndup = struct.unpack_from("<III", u, 24)

    def cstr(p):
        e = u.index(b"\0", p)
        return u[p:e].decode("cp1251", "replace"), e + 1
    first, after = cstr(36)
    import re
    redux = ndup > 0 or (after + 8 <= len(u) and struct.unpack_from("<I", u, after)[0] < 256
                         and bool(re.match(r"^content\d\d\.vfs\d$", first)) and u[after + 4] >= 0x20)
    p, packages = 36, []
    for _ in range(npk):
        name, p = cstr(p)
        levels = []
        if redux:
            c = struct.unpack_from("<I", u, p)[0]
            p += 4
            for _k in range(c):
                lv, p = cstr(p)
                levels.append(lv)
        packages.append((name, levels, struct.unpack_from("<I", u, p)[0]))
        p += 4
    DIR = 0x08 if redux else 0x10
    ents = []
    for i in range(nent):
        if p + 10 > len(u):
            raise ArchiveError(".vfx: index cut")
        fl, a = struct.unpack_from("<HH", u, p)
        if fl & DIR:
            e = [True, a, struct.unpack_from("<I", u, p + 4)[0], 0, 0, 0]
            q = p + 8
        else:
            off, size, packed = struct.unpack_from("<III", u, p + 4)
            e = [False, a, 0, off, size, packed]
            q = p + 16
        ln, key = u[q], u[q + 1]
        name = bytes(b ^ key for b in u[q + 2:q + 1 + ln]).decode("cp1251", "replace")
        if u[q + 1 + ln] != 0:
            raise ArchiveError(f".vfx: entry {i} is broken")
        ents.append(e + [name])
        p = q + 2 + ln
    files, seen, stack = [], set(), [(0, "", 0)]
    while stack:
        i, prefix, depth = stack.pop()
        if i >= len(ents) or i in seen or depth > 64:
            continue
        seen.add(i)
        is_dir, a, first_c, off, size, packed, name = ents[i]
        path = name if "\\" in name else (prefix + "\\" + name if prefix else name)
        if not is_dir:
            files.append((path, a, off, size, packed))
            continue
        for k in reversed(range(a)):
            stack.append((first_c + k, path, depth + 1))
    return redux, packages, files


# ---------------------------------------------------------------- archives
class FourAEntry(Entry):
    def __init__(self, path, data_file, offset, real, packed, codec):
        super().__init__(path, offset, real, packed, None if packed == real else codec)
        self.data_file = data_file


class FourAArchive(Archive):
    """A 4A game's content (content.vfi or content.vfx in `root`), its patches on top."""
    kind = "4a"

    def __init__(self, path):
        super().__init__(path)
        self.root = os.path.dirname(path)
        self.game = None
        self._handles = {}
        self.originals = {}       # path -> the entry a patch replaced (Metro 2033: level.bin with field names)
        low = os.path.basename(path).lower()
        if low.endswith(".vfi"):
            self._open_vfi(path)
        elif low.endswith(".vfx"):
            self._open_vfx(path)
        else:
            raise ArchiveError(f"{os.path.basename(path)}: not a 4A index")
        self.entries.sort(key=lambda e: e.path)
        self.info = {"layout": "4A " + GAMES.get(self.game, "?"), "files": len(self.entries)}

    def _file(self, name):
        p = os.path.join(self.root, name)
        if not os.path.isfile(p):
            want = name.lower()
            for f in os.listdir(self.root):
                if f.lower() == want:
                    return os.path.join(self.root, f)
            return None
        return p

    def _open_vfi(self, path):
        with open(path, "rb") as f:
            arcs = parse_vfi(f.read())
        by, missing = {}, []
        for vfs, files in arcs:
            df = self._file(vfs)
            if df is None:
                missing.append(vfs)
                continue
            for name, off, size, packed in files:
                if size or packed:
                    p = _norm(name)
                    by[p.lower()] = FourAEntry(p, df, off, size, packed, "quicklz")
        ups = sorted((f for f in os.listdir(self.root) if f.lower().startswith("content.upk")),
                     key=lambda n: int("".join(ch for ch in n.rsplit("upk", 1)[-1] if ch.isdigit()) or 0))
        for up in ups:
            fp = os.path.join(self.root, up)
            try:
                with open(fp, "rb") as f:
                    zero, io = struct.unpack("<II", f.read(8))
                    if zero != 0 or io < 8 or io >= os.path.getsize(fp):
                        continue
                    f.seek(io)
                    tail = f.read()
            except (OSError, struct.error):
                continue
            for name, off, size, packed in parse_upk_index(tail):
                if size or packed:
                    p = _norm(name)
                    if p.lower() in by and p.lower() not in self.originals:
                        self.originals[p.lower()] = by[p.lower()]       # the release file a patch replaced
                    by[p.lower()] = FourAEntry(p, fp, off, size, packed, "quicklz")
        if not by:
            raise ArchiveError(f"{os.path.basename(path)}: data files missing: {', '.join(missing[:4])}")
        self.entries = list(by.values())
        self.game = "metro2033"

    def _open_vfx(self, path):
        idx = [path] + sorted(os.path.join(self.root, f) for f in os.listdir(self.root)
                              if f.lower().startswith("patch.vfx"))
        by, missing, redux = {}, set(), False
        for ix in idx:
            with open(ix, "rb") as f:
                r, packages, files = parse_vfx(f.read())
            redux = redux or r
            for name, pkg, off, size, packed in files:
                if pkg >= len(packages):
                    continue
                df = self._file(packages[pkg][0])
                if df is None:
                    missing.add(packages[pkg][0])
                    continue
                p = _norm(name)
                by[p.lower()] = FourAEntry(p, df, off, size, packed, "lz4" if r else "quicklz")
        if not by:
            raise ArchiveError(f"{os.path.basename(path)}: data files missing: {', '.join(sorted(missing)[:4])}")
        self.entries = list(by.values())
        has = lambda pre: any(k.startswith(pre) for k in by)  # noqa: E731
        if redux:
            self.game = "metro2033_redux" if has("maps/2033/") or "2033" in self.root.lower() else "metro_ll_redux"
        else:
            self.game = "metro_ll"

    def read(self, e):
        f = self._handles.get(e.data_file)
        if f is None:
            f = self._handles[e.data_file] = open(e.data_file, "rb")
        f.seek(e.offset)
        raw = f.read(e.packed)
        if e.packed == e.real:
            return raw
        return lz4_chain(raw, e.real) if e.method == "lz4" else quicklz(raw, e.real)

    def read_original(self, path):
        """the file as the release had it, before the patches (None if no patch replaced it)"""
        e = self.originals.get(_norm(path).lower())
        return self.read(e) if e is not None else None

    def close(self):
        for f in self._handles.values():
            f.close()
        self._handles = {}


def index_of(root):
    """the 4A index in a game folder (content.vfx before content.vfi) or None"""
    try:
        names = {f.lower(): f for f in os.listdir(root)}
    except OSError:
        return None
    for n in ("content.vfx", "content.vfi"):
        if n in names:
            return os.path.join(root, names[n])
    return None
