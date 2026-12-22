"""Source plugin (CS:GO) on synthetic files: VPK v2 with inline and part data, VTF (DXT1 and BGRA8888) into DDS,
VMT parsing (patch), the X-Ray axes and placements."""
import struct

import numpy as np

from suu.core import dds
from suu.plugins.source import bsp, game as G, vmt, vpk, vtf


def _vpk(tmp_path):
    files = [("vmt", "materials/a", "b", b"inline!"), ("txt", " ", "readme", b"x" * 10)]
    tree = b""
    part = b""
    for ext, d, n, data in files:
        tree += ext.encode() + b"\0" + d.encode() + b"\0" + n.encode() + b"\0"
        if ext == "vmt":
            tree += struct.pack("<IHHIIH", 0, len(data), 0x7FFF, 0, 0, 0xFFFF) + data
        else:
            tree += struct.pack("<IHHIIH", 0, 0, 0, len(part), len(data), 0xFFFF)
            part += data
        tree += b"\0\0"
    tree += b"\0"
    d = tmp_path / "pak01_dir.vpk"
    d.write_bytes(struct.pack("<IIIIIII", vpk.MAGIC, 2, len(tree), 0, 0, 0, 0) + tree)
    (tmp_path / "pak01_000.vpk").write_bytes(part)
    return d


def test_vpk(tmp_path):
    v = vpk.VPK(str(_vpk(tmp_path)))
    assert v.read("materials/a/b.vmt") == b"inline!" and v.read("readme.txt") == b"x" * 10
    arc = vpk.vfs_archive(str(tmp_path / "pak01_dir.vpk"))
    assert {e.path for e in arc.entries} == {"materials/a/b.vmt", "readme.txt"}


def _vtf(fmt, w, h, data):
    hdr = bytearray(80)
    hdr[0:4] = b"VTF\0"
    struct.pack_into("<III", hdr, 4, 7, 2, 80)
    struct.pack_into("<HHIHH", hdr, 16, w, h, 0, 1, 0)
    struct.pack_into("<i", hdr, 52, fmt)
    hdr[56] = 1
    struct.pack_into("<i", hdr, 57, -1)
    return bytes(hdr) + data


def test_vtf():
    px = np.zeros((4, 4, 4), np.uint8)
    px[..., 0], px[..., 1], px[..., 2], px[..., 3] = 10, 20, 30, 255        # B G R A
    d = vtf.to_dds(_vtf(12, 4, 4, px.tobytes()))
    w, h, out, _i = dds.decode(d)
    o = np.frombuffer(out, np.uint8).reshape(h, w, 4)
    assert (w, h) == (4, 4) and abs(int(o[0, 0, 0]) - 30) <= 3 and abs(int(o[0, 0, 2]) - 10) <= 3
    block = struct.pack("<HHI", 0xF800, 0xF800, 0)                          # one red DXT1 block
    d = vtf.to_dds(_vtf(13, 4, 4, block))
    assert d[84:88] == b"DXT1" and dds.info(d)["width"] == 4


def test_vmt_and_axes():
    sh, kv = vmt.parse('"WorldVertexTransition" { "$basetexture" "de/a" "$basetexture2" "de/b" $alphatest 1 }')
    assert sh == "worldvertextransition" and kv["$basetexture2"] == "de/b" and vmt.on(kv, "$alphatest")
    assert vmt.stem("Materials\\De\\A.VMT") == "de/a"
    # 72 units up (a player) is 1.83 m up in X-Ray; Source's +x stays +x, +y (left) is X-Ray's +z
    assert np.allclose(G.xr([0, 0, 72]), [0, 1.8288, 0]) and np.allclose(G.xr([0, 1, 0]), [0, 0, 0.0254])
    M = bsp.angle_matrix((0, 90, 0), (100, 0, 0))                           # yaw 90: forward is +y
    W = G.xr_matrix(M)
    assert np.allclose(np.array([1.0, 0, 0]) @ W[:3, :3], [0, 0, 1]) and np.allclose(W[3, :3], [2.54, 0, 0])
    # a floor seen from above faces up after orient()
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float64)
    idx = G.orient(P, np.array([[0, 1, 2]]), np.tile([0.0, 1.0, 0.0], (3, 1)))
    n = np.cross(P[idx[0, 1]] - P[idx[0, 0]], P[idx[0, 2]] - P[idx[0, 0]])
    assert n[1] > 0


def test_wvt_split():
    idx = np.array([[0, 1, 2], [1, 2, 3], [3, 4, 5]])
    alpha = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    out = dict(G.wvt_split(idx, alpha))
    assert out[0].tolist() == [[0, 1, 2]] and out[G.WVT_LEVELS - 1].tolist() == [[3, 4, 5]]
    mid = [k for k in out if 0 < k < G.WVT_LEVELS - 1]
    assert len(mid) == 1 and out[mid[0]].tolist() == [[1, 2, 3]]
