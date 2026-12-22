"""Source 2 (CS2) on synthetic data: a resource with a vtex DATA block (DXT1 and RGBA mips, LZ4-packed and plain)
into DDS, the 3x4 placements, light entities, texture stems, normal unpacking and the plugin's map nodes."""
import os
import struct

import numpy as np

from suu.core import dds
from suu.plugins.source import game2 as G2, s2codec, s2mesh, vtex


def _resource(data_block, tail=b""):
    """a resource (header v12) with one DATA block, then `tail` (the mips of a vtex)"""
    hdr = struct.pack("<IHHII", 0, 12, 0, 8, 1)
    data_off = 16 + 12
    table = b"DATA" + struct.pack("<II", data_off - (16 + 4), len(data_block))
    return hdr + table + data_block + tail


def _vtex_data(w, h, fmt, mips, comp=None):
    d = bytearray(40)
    struct.pack_into("<HH", d, 0, 1, 0)
    struct.pack_into("<HHH", d, 20, w, h, 1)
    d[26], d[27] = fmt, mips
    if comp is None:
        struct.pack_into("<II", d, 32, 0, 0)
        return bytes(d)
    # one extra data entry: COMPRESSED_MIP_SIZE, method 1, a list of sizes per mip
    ex = 40
    struct.pack_into("<II", d, 32, ex - 32, 1)
    entry = struct.pack("<II", 4, 12 - 4) + struct.pack("<I", 0)        # type, offset to its data (right after)
    body = struct.pack("<III", 1, 8, len(comp)) + struct.pack(f"<{len(comp)}i", *comp)
    return bytes(d) + entry + body


def _lz4_literal(raw):
    """an LZ4 block of literals only"""
    n = len(raw)
    tok = min(n, 15) << 4
    out = bytearray([tok])
    if n >= 15:
        k = n - 15
        while k >= 255:
            out.append(255)
            k -= 255
        out.append(k)
    return bytes(out) + raw


def test_vtex_dxt1_and_rgba():
    blk = bytes([0xFF, 0xFF, 0x00, 0x00]) + b"\0" * 4                     # white DXT1 block
    data = _vtex_data(8, 8, vtex.DXT1, 2)
    u = _resource(data, blk + blk * 4)                                      # mip 1 (4x4) first, then mip 0
    d, fmt = vtex.to_dds(u)
    assert fmt == vtex.DXT1 and d[:4] == b"DDS "
    w, h, px, _i = dds.decode(d)
    assert (w, h) == (8, 8) and np.frombuffer(px, np.uint8).reshape(8, 8, 4)[..., :3].min() == 255
    px0 = bytes([10, 20, 30, 255])
    # 4x4 RGBA (64 bytes) as LZ4: 4 literals + a 56-byte match at offset 4, then 4 literals
    packed = bytes([0x4F]) + px0 + struct.pack("<H", 4) + bytes([37]) + bytes([0x40]) + px0
    rgba1 = bytes([1, 2, 3, 4]) * 4                                          # 2x2, stored plain
    u = _resource(_vtex_data(4, 4, vtex.RGBA, 2, comp=[len(packed), 16]), rgba1 + packed)
    d, fmt = vtex.to_dds(u)
    w, h, px, _i = dds.decode(d)
    a = np.frombuffer(px, np.uint8).reshape(-1, 4)
    assert (w, h) == (4, 4) and (a == np.array([10, 20, 30, 255])).all()


def test_lz4_python_fallback():
    out = bytearray(5)
    s2codec._lz4_py(_lz4_literal(b"hello"), out, 0)
    assert bytes(out) == b"hello"


def test_placements_and_lights():
    M = G2._from3x4([1, 0, 0, 10, 0, 1, 0, 20, 0, 0, 1, 30])
    assert np.allclose(np.array([1.0, 2, 3, 1]) @ M, [11, 22, 33, 1])
    lp = G2._light({"classname": "light_spot", "origin": np.array([0.0, 0, 100]), "angles": np.array([90.0, 0, 0]),
                    "color": np.array([255, 128, 0]), "brightness_legacy": 4.0, "range": 400.0, "outer_angle": 30.0})
    assert np.allclose(lp["dir"], [0, -1, 0], atol=1e-6) and np.isclose(lp["cone"], np.radians(60))
    assert np.allclose(lp["pos"], [0, 2.54, 0]) and lp["color"][0] == 1.0 and np.isclose(lp["range"], 10.16)
    omni = G2._light({"classname": "light_omni2", "origin": np.zeros(3), "color": np.array([255, 255, 255]),
                      "brightness": 3.0, "range": 100.0, "outer_angle": 180.0})
    assert "dir" not in omni and np.isclose(omni["brightness"], 1.0)


def test_texture_stem_and_normals():
    assert G2.HASH.sub("", "de_dust/x_color_psd_755e7eb9") == "de_dust/x_color"
    assert G2.strip("Materials\\A.vmat_c") == "materials/a.vmat"
    p = np.array([(512 << 22) | (512 << 12)], np.int64)                   # a packed tangent frame: about +Z
    n = s2mesh._normals_frame2(p)
    assert n[0, 2] > 0.99


def test_plugin_map_nodes(tmp_path):
    from suu.plugins.source import PLUGIN
    root = tmp_path / "Counter-Strike Global Offensive"
    cs = root / "game" / "csgo"
    (cs / "maps").mkdir(parents=True)
    (cs / "pak01_dir.vpk").write_bytes(b"")
    (cs / "gameinfo.gi").write_bytes(b"")
    (cs / "maps" / "de_test.vpk").write_bytes(b"")
    (cs / "maps" / "de_test_vanity.vpk").write_bytes(b"")
    assert G2.game_dir(str(root)) == str(cs)

    class Vfs:
        source = str(root)

    class Node:
        def __init__(self, p):
            self.disk, self.name, self.is_dir = str(p), os.path.basename(str(p)), False
    h = PLUGIN.level_of(Node(cs / "maps" / "de_test.vpk"), Vfs())
    assert h == {"dir": str(cs), "map": "de_test", "s2": True}
    assert PLUGIN.level_of(Node(cs / "maps" / "de_test_vanity.vpk"), Vfs()) is None
    assert PLUGIN.level_name(h) == "cs2_de_test" and PLUGIN.detect(Vfs()) == "cs2"


def test_skins_and_tints():
    class Res:
        def kv(self, t):
            return {"m_materialGroups": [{"m_name": "default", "m_materials": ["materials/a.vmat", "materials/b.vmat"]},
                                         {"m_name": "red", "m_materials": ["materials/a_red.vmat", "materials/b.vmat"]}]}
    over = G2.Game2._skin(Res(), "red")
    assert over == {"materials/a.vmat": "materials/a_red.vmat", "materials/b.vmat": "materials/b.vmat"}
    assert G2.Game2._skin(Res(), 1) == over and G2.Game2._skin(Res(), 5) is None
    g = G2.Game2.__new__(G2.Game2)
    g.derived, g._tinted = {}, {}
    assert g.tint_stem("x", (1, 1, 1)) == "x"
    st = g.tint_stem("x", (0.5, 0.25, 1.0))
    assert g.derived[st] == ("tint", "x", (0.5, 0.25, 1.0), "")
    m = g.tinted({"name": "m", "texture": "x", "texture2": "", "tool": False}, (0.5, 0.25, 1.0))
    assert m["texture"] == st and m["name"] != "m" and m["texture2"] == ""
