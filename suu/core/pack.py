"""X-Ray archives written: files -> a .db (or .xdb) the games read, as xrCompress makes them.

Layout ("game" table, the one SoC 1.0006, CS and CoP all read):
  chunk 0x29A  header (LTX, CS/CoP: entry_point - where the archive's paths start; SoC skips the chunk)
  chunk 0      the files' data, one after another (offsets in the table are from the start of the file)
  chunk 1      the table, not compressed and not encrypted: the engine's open_chunk decrypts and unpacks only a
               chunk with the compressed bit, so an open table is read by every game (SoC's retail key included)
  table record: u16 size (= len(name) + 16), u32 real size, u32 packed size, u32 crc32, name (cp1251, "\\"
               separators, no terminating zero), u32 offset
Files are stored as they are (real == packed): the engine reads them straight, without LZO."""
import os
import struct
import zlib

HEADER_ID, DATA_ID, TABLE_ID = 0x29A, 0, 1


class PackError(ValueError):
    pass


def header_text(entry_point="gamedata", creator="S.T.A.L.K.E.R. Ultimate Unpacker"):
    ep = "$fs_root$" + ("\\" + entry_point.strip("/\\").replace("/", "\\") if entry_point else "") + "\\"
    return ("[header]\r\nauto_load = true\r\nlevel_name = single\r\nlevel_ver = 1.0\r\n"
            f"entry_point = {ep}\r\ncreator = \"{creator}\"\r\nlink = \"\"\r\n")


def pack(out_path, items, entry_point="gamedata", progress=None, header=True):
    """items: [(path inside the archive, source)] - source: a file on disk (str) or a callable giving the bytes.
    Paths are relative to the entry point ("textures/foo.dds"). -> {"files", "bytes", "path"}"""
    items = sorted(((p.replace("\\", "/").strip("/"), s) for p, s in items), key=lambda x: x[0].lower())
    seen = set()
    for p, _s in items:
        k = p.lower()
        if not p or k in seen:
            raise PackError(f"a path twice or empty: {p!r}")
        seen.add(k)
    tmp = out_path + ".part"
    rows = []
    total = 0
    with open(tmp, "wb") as f:
        if header:
            h = header_text(entry_point).encode("cp1251")
            f.write(struct.pack("<II", HEADER_ID, len(h)) + h)
        data_at = f.tell()
        f.write(struct.pack("<II", DATA_ID, 0))          # its size once the data is written
        for i, (p, src) in enumerate(items):
            if progress and i % 20 == 0:
                progress(i, len(items), p)
            if callable(src):
                b = src()
            else:
                with open(src, "rb") as g:
                    b = g.read()
            if b is None:
                raise PackError(f"{p}: no data")
            off = f.tell()
            f.write(b)
            total += len(b)
            rows.append((p, len(b), zlib.crc32(b) & 0xFFFFFFFF, off))
        end = f.tell()
        size = end - data_at - 8
        if size > 0xFFFFFFFF or end > 0xFFFFFFFF:
            raise PackError("an archive is at most 4 GB: split the files into several")
        tab = bytearray()
        for p, n, crc, off in rows:
            name = p.replace("/", "\\").encode("cp1251", "replace")
            tab += struct.pack("<HIII", len(name) + 16, n, n, crc) + name + struct.pack("<I", off)
        f.write(struct.pack("<II", TABLE_ID, len(tab)) + bytes(tab))
        f.seek(data_at)
        f.write(struct.pack("<II", DATA_ID, size))
    os.replace(tmp, out_path)
    if progress:
        progress(len(items), len(items), "")
    return {"files": len(rows), "bytes": total, "path": out_path}


def folder_items(folder):
    """every file under a folder on disk -> [(relative path, its path)]"""
    out = []
    for root, _dirs, files in os.walk(folder):
        for fn in files:
            p = os.path.join(root, fn)
            out.append((os.path.relpath(p, folder).replace(os.sep, "/"), p))
    return out
