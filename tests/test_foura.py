"""Metro (4A Engine) archives: indexes, patches, LZ4 chains, texture pieces (synthetic files)."""
import struct

from suu.plugins.metro import foura, foura_tex
from suu.core.vfs import VFS


def _xor(name, key):
    return bytes(b ^ key for b in name.encode()) + bytes([0 ^ key])


def _vfi(vfs_name, files):
    """files: [(path, offset, size, packed)] -> content.vfi bytes"""
    recs = b""
    for i, (path, off, size, packed) in enumerate(files):
        key = 0x5A + i
        nm = _xor(path, key)
        recs += struct.pack("<IIIII", key, off, size, packed, len(nm)) + nm
    c0 = vfs_name.encode() + b"\0" + struct.pack("<I", 1000)
    body = struct.pack("<II", 0, len(c0)) + c0 + struct.pack("<II", 1, len(recs)) + recs
    return struct.pack("<II", 0xFFFFFFFF, 16) + bytes(16) + struct.pack("<II", 0, len(body)) + body


def test_vfi_with_a_patch(tmp_path):
    data = b"hello level" + b"textures!"
    (tmp_path / "content.vfs0").write_bytes(data)
    (tmp_path / "content.vfi").write_bytes(_vfi("content.vfs0", [("content\\maps\\l00\\level", 0, 11, 11),
                                                                  ("content\\textures\\a.512", 11, 9, 9)]))
    # content.upk0: u32 0, u32 index offset, the files, the index (chunk 1 with full names)
    pdata = b"patched level!"
    nm = _xor("content\\maps\\l00\\level", 7)
    rec = struct.pack("<IIIII", 7, 8, len(pdata), len(pdata), len(nm)) + nm
    index = bytes(8) + struct.pack("<II", 1, len(rec)) + rec
    (tmp_path / "content.upk0").write_bytes(struct.pack("<II", 0, 8 + len(pdata)) + pdata + index)
    a = foura.FourAArchive(str(tmp_path / "content.vfi"))
    by = {e.path: e for e in a.entries}
    assert a.game == "metro2033" and set(by) == {"maps/l00/level", "textures/a.512"}
    assert a.read(by["maps/l00/level"]) == b"patched level!"
    assert a.read(by["textures/a.512"]) == b"textures!"
    v = VFS.mount(str(tmp_path), scan=True)
    assert v.find("content/maps/l00/level").read() == b"patched level!"


def test_lz4_chain_refers_back_across_blocks():
    # block 1: literals "abcdefgh"; block 2: a match 8 back (into block 1) of length 8
    b1 = bytes([0x80]) + b"abcdefgh"
    b2 = bytes([0x04]) + struct.pack("<H", 8)           # 0 literals, match length 4 + 4 = 8, offset 8
    src = struct.pack("<II", 8 + len(b1), 8) + b1 + struct.pack("<II", 8 + len(b2), 8) + b2
    out = b"abcdefghabcdefgh"
    assert foura.lz4_chain(src, 16) == out
    from suu.core import fast
    if fast.native is not None and hasattr(fast.native, "lz4_chain"):
        assert fast.native.lz4_chain(src, 16) == out


def test_quicklz_stored_block():
    raw = b"0123456789"
    blk = bytes([0x4C]) + bytes([3 + len(raw), len(raw)]) + raw      # flags: level 3, not compressed, short header
    assert foura.quicklz(blk, len(raw)) == raw


def test_texture_pieces_to_dds():
    d512 = bytes(foura_tex._chain(512, 8))                 # DXT1 512 with all its mips
    d1024 = bytes(foura_tex._dxt(1024, 1024, 8))            # DXT1 1024, top level only
    dds = foura_tex.dds_from_pieces([(512, d512), (1024, d1024)])
    w, h, mips = struct.unpack_from("<II", dds, 12) + struct.unpack_from("<I", dds, 28)
    assert (w, h) == (1024, 1024) and mips == 11 and dds[84:88] == b"DXT1"
    assert len(dds) == 128 + len(d1024) + len(d512)
