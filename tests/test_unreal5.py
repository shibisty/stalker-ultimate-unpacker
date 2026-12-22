"""Unreal Engine 5 (S.T.A.L.K.E.R. 2) on synthetic data: an IoStore container (.utoc + .ucas with stored and Oodle
blocks, the directory index, BLAKE3 chunk hashes), the Oodle stream layers the Python twin shares with the Rust one
(stored blocks, memset quanta), BLAKE3, a zen package with its name batch, the class schema form and
unversioned properties, a Texture2D mip into DDS, and package names."""
import os
import struct
import zlib

import numpy as np
import pytest

from suu.plugins.unreal5 import blake3, iostore, kraken_py, props as P, schema as S, texture as T, zen


def _fstr(s):
    b = s.encode("latin1") + b"\0"
    return struct.pack("<i", len(b)) + b


def _oodle_stored(data):
    """an Oodle stream of stored 256 KB blocks"""
    out = bytearray()
    for i in range(0, len(data), 0x40000):
        out += bytes([0x4C, 0x06]) + data[i:i + 0x40000]
    return bytes(out)


def _oodle_memset(byte, size):
    return bytes([0x0C, 0x06]) + bytes([0x07, 0xFF, 0xFF, byte])   # quantum header 0x3ffff with 1 << 18


def test_oodle_layers():
    d = os.urandom(300_000)
    assert kraken_py.decompress(_oodle_stored(d), len(d)) == d
    assert kraken_py.decompress(_oodle_memset(0x5A, 1000), 1000) == b"\x5a" * 1000
    with pytest.raises(kraken_py.OodleError):
        kraken_py.decompress(bytes([0x0C, 0x08, 0, 0, 0]), 100)                    # Mermaid


def test_blake3_known():
    assert blake3.blake3(b"").hex().startswith("af1349b9f5f9a1a6a0404dea36dcc949")
    assert blake3.blake3(b"abc").hex().startswith("6437b3ac38465133ffb63b75273a8db5")


def _utoc(tmp, files, block=0x20000):
    """a container of `files` [(path, bytes, compressed)]: chunk ids from the index, one block per file"""
    ucas, blocks, chunks, off = bytearray(), [], [], 0
    for i, (_p, data, comp) in enumerate(files):
        payload = _oodle_stored(data) if comp else data
        blocks.append((len(ucas), len(payload), len(data), 1 if comp else 0))
        chunks.append((struct.pack("<Q", 1000 + i) + b"\0\0\0\x01", off, len(data)))
        ucas += payload + b"\0" * ((-len(payload)) % 16)
        off += block
    ec = len(files)
    hdr = bytearray(144)
    hdr[:16] = iostore.MAGIC
    hdr[16] = 8
    struct.pack_into("<8I", hdr, 20, 144, ec, len(blocks), 12, 1, 32, block, 0)
    struct.pack_into("<I", hdr, 52, 1)
    hdr[80] = iostore.FLAG_INDEXED | iostore.FLAG_COMPRESSED
    struct.pack_into("<Q", hdr, 88, 1 << 40)
    body = b"".join(c[0] for c in chunks)
    body += b"".join(c[1].to_bytes(5, "big") + c[2].to_bytes(5, "big") for c in chunks)
    body += b"".join(b[0].to_bytes(5, "little") + b[1].to_bytes(3, "little") + b[2].to_bytes(3, "little") +
                     bytes([b[3]]) for b in blocks)
    body += b"Oodle".ljust(32, b"\0")
    # directory index: root "" -> dir "Game" -> its files; names: Game, file names
    names = ["Game"] + [p.rsplit("/", 1)[-1] for p, _d, _c in files]
    NONE = 0xFFFFFFFF
    dirs = struct.pack("<4I", NONE, 1, NONE, NONE) + struct.pack("<4I", 0, NONE, NONE, 0)
    fl = b"".join(struct.pack("<3I", i + 1, i + 1 if i + 1 < ec else NONE, i) for i in range(ec))
    di = _fstr("../../../") + struct.pack("<I", 2) + dirs + struct.pack("<I", ec) + fl + struct.pack("<I", len(names))
    di += b"".join(_fstr(n) for n in names)
    struct.pack_into("<I", hdr, 48, len(di))
    metas = b"".join(blake3.blake3(d, 20) + b"\0\0\0\0" for _p, d, _c in files)
    path = os.path.join(tmp, "pakchunk0-Windows.utoc")
    with open(path, "wb") as f:
        f.write(bytes(hdr) + body + di + metas)
    with open(path[:-5] + ".ucas", "wb") as f:
        f.write(ucas)
    return path


def test_iostore_container(tmp_path):
    a, b = os.urandom(5000), b"\x11" * 70_000
    path = _utoc(str(tmp_path), [("Game/A.uasset", a, True), ("Game/B.ubulk", b, False)])
    rd = iostore.IoStoreReader(path)
    assert rd.toc.version == 8 and rd.toc.methods == ["None", "Oodle"]
    assert [c.path for c in rd.toc.chunks] == ["Game/A.uasset", "Game/B.ubulk"]
    assert rd.read(0, verify=True) == a and rd.read(1, verify=True) == b
    assert rd.read_range(1, 100, 50) == b[100:150]
    rd.close()


def test_package_names():
    assert iostore.package_name_of("Stalker2/Content/_Stalker_2/x/SM_a.uasset") == "/Game/_Stalker_2/x/SM_a"
    assert iostore.package_name_of("Engine/Content/EngineMaterials/M.uasset") == "/Engine/EngineMaterials/M"
    assert iostore.package_name_of("Stalker2/Plugins/Foo/Content/T.ubulk") == "/Foo/T"


def _name_batch(names):
    s = b"".join(n.encode("latin1") for n in names)
    hdr = struct.pack("<IIQ", len(names), len(s), 0xC1640000) + b"\0" * 8 * len(names)
    return hdr + b"".join(struct.pack(">H", len(n)) for n in names) + s


def test_zen_package_and_props():
    names = ["/Game/T_x", "T_x", "None"]
    nb = _name_batch(names)
    # summary: no versioning, header size, name, flags, offsets; then names, bulk map, hashes/imports/exports
    head_fixed = 0x34
    p_after_names = head_fixed + len(nb)
    bulk = struct.pack("<Q", 0) + struct.pack("<q", 32) + struct.pack("<qqqI4x", 0, 0, 4, 0x40)
    hashes_off = p_after_names + len(bulk)
    imports_off = hashes_off
    exports_off = imports_off
    exp = struct.pack("<QQIIQQQQQI4x", 0, 9, 1, 0, zen.NULL_INDEX, 0x4000000000000001, zen.NULL_INDEX,
                      zen.NULL_INDEX, 0xABC, 0)
    bundle_off = exports_off + len(exp)
    header_size = bundle_off
    summary = struct.pack("<5I", 0, header_size, 0, 0, 0) + struct.pack("<i", 0) + \
        struct.pack("<4i", hashes_off, imports_off, exports_off, bundle_off) + struct.pack("<iii", 0, 0, 0)
    assert len(summary) == head_fixed
    # export data: an unversioned header (one fragment: 1 value, last) + Int 42 + Bool + 4 bytes inline bulk
    data = struct.pack("<H", (2 << 9) | 0x100) + struct.pack("<i", 42) + b"\x01" + b"\0\0\0"
    pkg = summary + nb + bulk + exp + data
    pk = zen.parse(pkg)
    assert pk.name == "/Game/T_x" and pk.exports[0].name == "T_x" and pk.exports[0].public_hash == 0xABC
    assert pk.bulk == [(0, 0, 4, 0x40)]
    schema = S.Schema({"Thing": (None, [("Count", 1, ("Int",)), ("On", 1, ("Bool",))])}, {})
    e = pk.exports[0]
    r = P.Reader(pk.bytes, e.offset, e.offset + e.size, pk.names)
    assert P.PropsReader(schema).read(r, "Thing") == {"Count": 42, "On": True}


def test_schema_form():
    # GMVS v1: strings [Thing, Count, E, A, B], enum E {A: 0, B: 2}, struct Thing (no super) {Count: Int}
    body = bytearray(b"GMVS\x01")
    strings = ["Thing", "Count", "E", "A", "B"]
    body.append(len(strings))
    for s in strings:
        body.append(len(s))
        body += s.encode()
    body += bytes([1, 2, 2, 3, 0, 4, 4])                       # 1 enum: E, 2 values: A=0, B=zz(4)=2
    body += bytes([1, 0, 0, 1, 1, 1, S.TAGS.index("Int")])     # 1 struct: Thing, no super, 1 prop Count dim 1 Int
    s = S.decode(bytes(body))
    assert s.enums["E"] == (["A", "B"], [0, 2]) and s.props("Thing") == [("Count", 1, ("Int",))]
    assert s.enum_name("E", 2) == "B"
    assert S.decode(zlib.decompress(zlib.compress(bytes(body)))).structs["Thing"][0] is None


def test_texture_mip_to_dds():
    from suu.core import dds
    t = T.UeTexture()
    t.format, t.vt, t.width, t.height = "PF_DXT1", None, 8, 8
    blk = bytes([0xFF, 0xFF, 0, 0]) + b"\0" * 4                    # white
    t.mips = [(8, 8, ("inline", blk * 4)), (4, 4, ("inline", blk))]
    d, w, h, fmt = T.to_dds(t, None, 2048)
    W, H, px, _i = dds.decode(d)
    assert (W, H) == (8, 8) and np.frombuffer(px, np.uint8).reshape(8, 8, 4)[..., :3].min() == 255
    d, w, h, fmt = T.to_dds(t, None, 4)
    assert (w, h) == (4, 4)
    assert T.morton2(3, 1) == 0b0111
