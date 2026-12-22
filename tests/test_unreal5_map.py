"""S.T.A.L.K.E.R. 2 maps on synthetic data: UE transforms, landscape heights and chunks (skirt, winding), packed
instance transforms, baked foliage records, spline bending, the LOD skip of static meshes, blend modes, the world's
helpers and the view's choice of a mesh's kind."""
import struct

import numpy as np

from suu.plugins.unreal5 import foliage as F, landscape as L, map as MP, mesh as M, spline as SP, world as W, xform as X
from suu.plugins.unreal5.game import _blend_kind, _merge, xr
from suu.plugins.unreal5.props import Reader
from suu.ui import scene as sc


def test_transform_yaw_and_chain():
    T = X.transform([100, 0, 0], [0, 90, 0], [2, 2, 2])          # yaw 90: X -> Y, scale 2, then moved
    p = np.array([1.0, 0, 0, 1]) @ T
    assert np.allclose(p[:3], [100, 2, 0], atol=1e-9)
    P = X.transform([0, 0, 50], [0, 0, 0], [1, 1, 1])
    assert np.allclose((np.array([0, 0, 0, 1.0]) @ (T @ P))[:3], [100, 0, 50])
    Ms = X.transforms([[0, 0, 0]] * 2, [[0, 0, 0], [90, 0, 0]], [[1, 1, 1]] * 2)
    assert np.allclose(np.array([1.0, 0, 0]) @ Ms[1][:3, :3], [0, 0, 1], atol=1e-9)   # pitch 90: X -> Z


def test_landscape_heights_and_chunk():
    g = L.LandscapeGrid(4, 2, 2, (0.0, 0.0))                    # 4 quads, 2 subsections of 2 quads: 6 texels
    hm = np.zeros((6, 6, 4), np.uint8)
    v = 32768 + 128 * 3                                         # height 3 units
    hm[..., 0], hm[..., 1] = v >> 8, v & 255
    h = L.heights(g, hm)
    assert h.shape == (5, 5) and np.allclose(h, 3)
    xs = L.axis(4, 2)
    assert list(xs) == [0, 2, 4] and list(L.axis(5, 2)) == [0, 2, 4, 5]
    hs = L.resample(h, L.axis(4, 1), xs)
    P, N, UV, I = L.chunk(hs, xs, X.transform([1000, 0, 0], [0, 0, 0], [100, 100, 100]), 200, lambda x, y: (x / 4, y / 4))
    n = len(xs)
    assert len(P) == n * n + 4 * (n - 1) and len(I) == (n - 1) ** 2 * 2 + 4 * (n - 1) * 2
    assert np.allclose(P[:n * n, 2], 300) and np.allclose(P[n * n:, 2], 100)        # the skirt hangs 2 m down
    assert np.allclose(N[:n * n], [0, 0, 1])
    a, b, c = P[I[0]]
    assert np.cross(b - a, c - a)[2] < 0                         # UE order kept (as the game's meshes)


def test_color_tile():
    name, uv = MP.color_tile(1016 + 254, 0, 254, 0)
    assert name == "ue5terrain@0_1_0" and np.allclose(uv(0, 0), (0.25, 0.0))
    name, uv = MP.color_tile(4064, 4064, 254, 3)
    assert name == "ue5terrain@3_0_0" and np.allclose(uv(0, 0), (0.5, 0.5))


def test_packed_instances():
    hs = np.array([1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0], np.float16).tobytes()
    rec = hs + struct.pack("<4f", 10, 20, 30, 1)
    blob = b"\x01\x00" + bytes([3]) + struct.pack("<ii", 40, 2) + rec * 2 + struct.pack("<ii", 4, 2) + struct.pack("<2f", 0, 0)
    r = Reader(blob, 0, len(blob), [])
    Ms = MP.packed_instances(r, 1)
    assert Ms.shape == (2, 4, 4) and np.allclose(Ms[0][1, :3], [0, 2, 0]) and np.allclose(Ms[1][3], [10, 20, 30, 1])
    assert MP.packed_instances(Reader(b"\0" * 32, 0, 32, []), 0) is None


def test_foliage_records():
    s = {"cell": 3, "cells": 4, "num": 2, "scale_mode": 0, "height8": False,
         "min": [[0, 0, 0], [1, 1, 1], [0, 0, 0]], "max": [[0, 360, 0], [3, 3, 3], [100, 100, 50]], "bulk": 0}
    assert F.record_size(s) == 3 + 1 + 4 + 2
    data = bytes([0, 0, 0, 0]) + struct.pack("<3H", 0, 0, 0) + bytes([0, 0, 0, 255]) + struct.pack("<3H", 65535, 65535, 65535)
    Ms = F.sub_transforms(s, data, 1000)
    assert np.allclose(Ms[0][3, :3], [1000, 1000, 0])             # cell 3 of 2×2: (1, 1)
    assert np.allclose(Ms[1][3, :3], [1100, 1100, 50]) and np.isclose(np.linalg.norm(Ms[1][0, :3]), 3)
    actor = {"BakedFoliage": {"TreeBakedFoliage": {"HISMsOrISMs": [{"Mesh": {"soft": "/Game/T/SM_tree.SM_tree"},
             "Subcomponents": [[{"NumTransforms": 2, "Ranges": {"ScaleMode": "EScale::NonUniform"}}], []]}]}}}
    ms = F.meshes(actor)
    assert ms[0]["mesh"] == "/Game/T/SM_tree" and ms[0]["subs"][0]["scale_mode"] == 2 and ms[0]["subs"][0]["cells"] == 2
    assert F.span(ms, [(100, 0, 20, 0)]) == (100, 20)


def test_spline_straight_and_bent():
    part = {"pos": np.array([[0.0, 0, 0], [100, 0, 0], [50, 10, 0]]), "nor": np.array([[0.0, 0, 1]] * 3)}
    straight = SP.bend([part], SP.params({}))[0]
    assert np.allclose(straight["pos"], part["pos"], atol=1e-6)
    p = SP.params({"SplineParams": {"EndPos": [0, 100, 0], "EndTangent": [0, 100, 0], "StartTangent": [100, 0, 0]}})
    bent = SP.bend([part], p)[0]
    assert np.allclose(bent["pos"][1], [0, 100, 0], atol=1e-6)


def test_static_mesh_lod_header_check():
    hdr = struct.pack("<Hi", 0, 1) + struct.pack("<5i", 0, 0, 12, 0, 30) + b"\0" * 30
    assert M._lod_header_at(Reader(hdr, 0, len(hdr), []), 0)
    bad = struct.pack("<Hi", 0, 1) + struct.pack("<5i", 0, 7, 12, 0, 30) + b"\0" * 30
    assert not M._lod_header_at(Reader(bad, 0, len(bad), []), 0)


def test_blend_modes_and_merge():
    assert _blend_kind("EBlendMode::BLEND_Masked") == 1 and _blend_kind("BLEND_Translucent") == 2
    assert _blend_kind("BLEND_Opaque") == 0 and _blend_kind(3) == 2
    assert _merge({"a": 1, "s": {"x": 1, "y": 2}}["s"], {"y": 5}) == {"x": 1, "y": 5}
    assert sc.kind_of({"kind": 0}, "trees/lod/grid") == 0 and sc.kind_of({}, "tree") == 1


def test_world_helpers():
    assert np.allclose(W.to_ue(xr([123.0, 45.0, 678.0])), [123, 45, 678])
    lo, hi = W.world_bounds()
    m = W.bounds_mesh(lo, hi)
    b = sc.build([m])
    assert b["grid"][3] > 1 and len(b["i"]) == 6
    assert MP.grid_of("/G/_Generated_/MainGrid_L0_X-27Y-40_DLAF335570") == "MainGrid"


def test_transfer_matrices_and_names():
    from suu.plugins.unreal5 import transfer as TR
    M = X.transform([100, 200, 300], [10, 30, 5], [1, 2, 3])
    p = np.array([12.0, -7.0, 4.0])
    want = xr(p @ M[:3, :3] + M[3, :3])
    Xm = TR.to_xray_matrix(M)
    assert np.allclose(xr(p) @ Xm[:3, :3] + Xm[3, :3], want)
    from suu.core.xform import compose, decompose
    pos, hpb, sc_ = decompose(Xm)
    assert np.allclose(compose(pos, hpb, sc_), Xm, atol=1e-9)        # scale before rotation survives the swap
    assert TR.tex_key("/Game/_Stalker_2/Env/Bricks/T_Brick-01_D#ab12") == "env/bricks/t_brick_01_d"
    assert TR.tex_key("/Game/Simplygon/T_x") == "simplygon/t_x"
    assert TR.flip([[0, 1, 2]]).tolist() == [[0, 2, 1]]


def test_terrain_base_mask_and_blender():
    import struct as st
    from suu.plugins.unreal5 import terrain as TE
    from suu.core import dxt, materials

    class G:
        def color_tile_dds(self, lv, tx, ty):
            img = np.zeros((1024, 1024, 4), np.uint8)
            img[..., 0] = (np.arange(1024) // 4)[None, :]
            img[..., 3] = 255
            return dxt.dds_dxt5(img, False)
    base = TE.base_image(G(), 254, 0, 254)
    assert base.shape == (256, 256, 4) and base[0, 0, 0] < base[0, -1, 0]
    ws = {"Steppe": np.ones((255, 255), np.float32), "Dry_soil": np.zeros((255, 255), np.float32)}
    ws["Dry_soil"][:, 200:] = 1
    m = TE.mask_image(ws, ["Steppe", "Dry_soil"])
    assert m.shape == (256, 256, 4) and m[0, 0].tolist() == [255, 0, 0, 0] and m[0, -1, 0] in (127, 128)
    assert TE.detail_scale(254) == 64
    # a shaders.xr with one BmmD blender: the copy gets our name and textures
    def s64(t):
        return t.encode() + b"\0" * (64 - len(t))
    blk = b"BmmD\0\0\0\0" + b"levels\\x_grass".ljust(128, b"\0") + b"\x01\0\0\0Detail map\0" + \
        b"\x03\0\0\0Name\0" + s64("detail\\a") + b"".join(b"\x03\0\0\0R2-" + c + b"\0" + s64("detail\\" + c.decode())
                                                     for c in (b"R", b"G", b"B", b"A"))
    sx = st.pack("<II", 0, 4) + b"head" + st.pack("<II", 2, len(blk) + 8) + st.pack("<II", 0, len(blk)) + blk
    new = TE.terrain_blender(sx, "levels\\s2_t", "s2\\d0", ["s2\\d0", "s2\\d1"])
    sh = materials.parse_shaders_xr(new)
    assert sh["levels\\s2_t"] == {"detail": "s2\\d0", "layers": ["s2\\d0", "s2\\d1", "s2\\d1", "s2\\d1"]}
    assert "levels\\x_grass" in sh and new.startswith(st.pack("<II", 0, 4) + b"head")
    assert len(materials.parse_shaders_xr(TE.terrain_blender(new, "levels\\s2_t", "a", ["b"]))) == 2   # replaced


def test_details_write():
    from suu.core import details as D
    P = np.array([[0, 0, 0], [0.5, 0, 0], [0, 1, 0]], np.float32)
    dm = D.dm_bytes(D.DETAIL_SHADER, "s2\\grass", 0.8, 1.2, P, np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))
    pos = np.array([[1.0, 5.0, 1.0]] * 10 + [[7.0, 6.0, 3.0]] * 3)
    data, rep = D.write([{"pos": pos, "dm": dm}])
    assert rep["models"] == 1 and rep["slots"] == 2 and rep["instances"] == 13
    ch = D._chunks(data)
    ver, n, ox, oz, sx, sz = st_unpack(ch[0])
    assert (ver, n) == (3, 1) and sx * sz * 16 == len(ch[2])
    m = D.parse_dm(D._chunks(ch[1])[0])
    assert m is not None


def st_unpack(b):
    import struct as st
    return st.unpack("<2I2i2I", b)


def test_bake_implicit_covers_uv():
    from suu.core import lightmap as lm
    C = np.array([[[0, 0, 0], [10, 0, 0], [0, 0, 10]], [[10, 0, 0], [10, 0, 10], [0, 0, 10]]], np.float64)
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [1, 1], [0, 1]]], np.float64)
    Nc = np.tile([0.0, 1.0, 0.0], (2, 3, 1))

    def light(P, N, prog):
        return np.full(len(P), 0.5), P[:, 0] / 10, np.tile([0.2, 0.4, 0.6], (len(P), 1))
    lmap, hemi = lm.bake_implicit(16, uv, C, Nc, light)
    assert lmap.shape == (16, 16, 4) and hemi.shape == (16, 16)
    assert (hemi == 128).all() and lmap[0, 0, 3] < lmap[0, 15, 3]          # sun grows with x = u
    assert tuple(lmap[8, 8, :3]) == (51, 102, 153)


def test_material_base_choice():
    from suu.plugins.unreal5.game import _pick_base, _placeholder, _recipe, _use_vt
    tex = {"Diffuse_Base": ("/Game/T/T_black", 1), "Diffuse_Base_VT": ("/Game/T/T_til_paint_D", 2),
           "Diffuse_R_VT": ("/Game/T/T_rust_D", 3)}
    assert _placeholder("/Game/T/T_black_VT") and not _placeholder("/Game/T/T_til_paint_D")
    assert _pick_base(tex)[0] == "Diffuse_Base_VT"                     # the plain one is a placeholder
    tex2 = {"Diffuse": ("/Game/T/T_a_D", 1), "Diffuse_VT": ("/Game/T/T_b_D", 2)}
    assert _pick_base(tex2)[0] == "Diffuse" and _pick_base(tex2, True)[0] == "Diffuse_VT"
    assert _use_vt({"switch": {"UseVirtualTexture_DoNotRename": True}}) is True
    assert _use_vt({"switch": {}}) is None
    assert _recipe({"tex": dict(tex, **{"RGB Mask": ("/Game/T/T_m", 4)})}) == "layered"
    assert _recipe({"tex": {"DiffuseTexture": ("/Game/T/T_d", 1), "OpacityMaskTexture": ("/Game/T/T_o", 2)}}) == "opacity"
    assert _recipe({"tex": tex2}) is None
    assert _recipe({"tex": dict(tex2, RHO_VT=("/Game/T/T_x_RHO", 5))}) == "rho"
    from suu.plugins.unreal5.transfer import tex_key
    assert tex_key("mat:/Game/_Stalker_2/vehicle/Materials/MI_Truck@ab12") == "mat/vehicle/materials/mi_truck"


def test_detail_textures_lose_bumps():
    from suu.core import details as D
    P = np.zeros((3, 3), np.float32)
    dm = D.dm_bytes(D.DETAIL_SHADER, "s2\\details\\grass_a", 1, 1, P, np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))
    data, _r = D.write([{"pos": np.array([[1.0, 0, 1]]), "dm": dm}])
    assert D.textures_of(data) == ["s2\\details\\grass_a"]
    ltx = ("[specification]\r\n\ts2\\details\\grass_a = bump_mode[use:s2\\details\\grass_a_bump], material[0.50]\r\n"
           "\ts2\\wall = bump_mode[use:s2\\wall_bump], material[0.50]\r\n")
    out = D.unbump_lines(ltx, D.textures_of(data))
    assert "grass_a_bump" not in out and "s2\\wall_bump" in out and "bump_mode[none]" in out
    assert D.unbump_lines("[specification]\r\n", ["x"]) is None


def test_details_density_as_planted():
    """write() densities make the engine's rules (one model a point, the biggest density is the cover) plant what
    was asked, per model"""
    import struct
    from suu.core import details as D
    rng = np.random.default_rng(1)
    P = np.array([[0, 0, 0], [0.1, 0.3, 0], [0.2, 0, 0.1]], np.float32)
    area, want = 40.0, [3.0, 1.5, 0.7, 0.3]
    models = []
    for k, w in enumerate(want):
        n = int(w * area * area)
        models.append({"pos": np.c_[rng.uniform(0, area, n), np.zeros(n), rng.uniform(0, area, n)],
                       "dm": D.dm_bytes(D.DETAIL_SHADER, f"t{k}", 1, 1, P, np.zeros((3, 2), np.float32),
                                        np.array([[0, 1, 2]]))})
    data, _rep = D.write(models)
    V = np.array([[-10, 0, -10], [60, 0, -10], [60, 0, 60], [-10, 0, 60]], np.float32)
    T = np.array([[0, 2, 1, 0], [0, 3, 2, 0]], "<u4")
    cf = struct.pack("<3I", 4, 4, 2) + struct.pack("<6f", -10, 0, -10, 60, 0, 60) + V.tobytes() + T.tobytes()
    meshes, _info = D.build(data, cf, 1e9)
    got = {m["texture"]: len(m["idx"]) / area ** 2 for m in meshes}
    for k, w in enumerate(want):
        assert abs(got[f"t{k}"] - w) < 0.25 * w + 0.1, (k, got)


def test_cluster_simplify():
    from suu.core.meshsimp import cluster
    n = 40
    g = np.stack(np.meshgrid(np.linspace(0, 100, n), np.linspace(0, 100, n)), -1).reshape(-1, 2)
    P = np.c_[g, np.sin(g[:, 0] / 10) * 5]
    a = np.arange(n * n).reshape(n, n)
    I = np.concatenate([np.stack([a[:-1, :-1], a[1:, :-1], a[:-1, 1:]], -1).reshape(-1, 3),
                        np.stack([a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 3)])
    parts = [{"pos": P, "uv": g / 100, "idx": I, "texture": "t"}]
    out = cluster(parts, 300)
    t = len(out[0]["idx"])
    assert 50 < t <= 300 and out[0]["idx"].max() < len(out[0]["pos"]) and out[0]["texture"] == "t"
    assert np.ptp(out[0]["pos"][:, 0]) > 90                  # the shape stays
    assert cluster(parts, 10 ** 6) is parts


def test_detail_textures_short():
    from suu.core import details as D
    P = np.zeros((3, 3), np.float32)
    long_t = "s2\\details\\mat\\simplygon\\lodrecipe\\materials\\m_sm_gra_nettle_03_lod0_a858b09c2ef77d3c0ac2_lod2_0"
    dms = [D.dm_bytes(D.DETAIL_SHADER, t, 1, 1, P, np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))
           for t in (long_t, "s2\\details\\grass_a")]
    data, _r = D.write([{"pos": np.array([[1.0, 0, 1]]), "dm": dms[0]}, {"pos": np.array([[3.0, 0, 1]]), "dm": dms[1]}])
    new, ren = D.short_textures(data)
    t = D.textures_of(new)
    assert len(ren) == 1 and ren[t[0]] == long_t and len(t[0]) <= D.DETAIL_NAME_MAX and t[1] == "s2\\details\\grass_a"
    assert t[0].startswith("s2\\details\\m_sm_gra_nettle_03")
    assert len(new) == len(data) - len(long_t) + len(t[0])
    from suu.plugins.unreal5.transfer import detail_key
    assert len("s2\\details\\" + detail_key("mat:/Game/Simplygon/LODRecipe/Materials/" + "x" * 90 + "@1")) <= 48


def test_overlays_dups():
    from suu.plugins.unreal5.transfer import overlays

    class Gm:
        def mesh_parts(self, mesh, *a):
            return [{"pos": np.array([[0, 0, 0], [100, 100, 0]], np.float32), "idx": np.zeros((0, 3), int)}]
    M = np.eye(4)[None].repeat(2, 0)
    M[1, 3, :3] = [500, 0, 0]
    places = [{"mesh": m, "M": M_, "layer": "Architecture", "export": None, "ovr": ()}
              for m, M_ in (("stucco", M[:1]), ("wall", M), ("wall", M[:1]))]
    dups, shifts = overlays(Gm(), places)             # parts sharing a pivot are not touched, a repeat is dropped
    assert dups == {(2, 0)} and shifts == {}


def test_black_box_inset():
    from suu.plugins.unreal5.transfer import inset
    P = np.array([[-100, -100, -100], [100, 100, 100]], float)
    M = np.eye(4)
    M[:3, :3] *= 2.0
    M[3, :3] = [10, 20, 30]
    Mi = inset(M, P, 3.0)
    W = P @ Mi[:3, :3] + Mi[3, :3]
    W0 = P @ M[:3, :3] + M[3, :3]
    assert np.allclose(W[1] - W0[1], -3) and np.allclose(W[0] - W0[0], 3)


def test_missing_textures():
    import struct
    from suu.core.transfer import missing_textures
    names = ["", "default/s2\\a,s2\\b", "levels\\x_terrain/s2\\t,lmap#1_1,lmap#1_2,s2\\t_lm", "def_vertex/levels\\x\\impl"]
    sh = struct.pack("<I", len(names)) + b"".join(n.encode() + b"\0" for n in names)
    files = {"levels/x/level": struct.pack("<II", 2, len(sh)) + sh, "textures/s2/b.dds": b"", "levels/x/s2/t_lm.dds": b""}
    assert missing_textures(files, "x", lambda rel: rel == "textures/s2/t.dds") == ["s2\\a"]


def test_section_overlaps():
    from suu.plugins.unreal5.transfer import section_overlaps
    quad = np.array([[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], float)
    I = np.array([[0, 1, 2], [0, 2, 3]])
    parts = [{"pos": quad, "idx": I}, {"pos": quad * 0.5 + [10, 10, 0.1], "idx": I},       # on the first
             {"pos": quad + [0, 0, 50], "idx": I}]                                        # above: apart
    assert section_overlaps(parts) == {1}
    parts[1]["idx"] = I[:, ::-1]                                                          # facing the other way
    assert section_overlaps(parts) == set()


def test_coplanar_pairs():
    from suu.plugins.unreal5.transfer import coplanar_pairs, overlays
    quad = np.array([[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], float)
    I = np.array([[0, 1, 2], [0, 2, 3]])

    class Gm:
        def mesh_parts(self, mesh, *a):
            return [{"pos": quad * (1.0 if mesh == "big" else 0.5), "idx": I}]
    M1, M2 = np.eye(4), np.eye(4)
    M2[3, :3] = [20, 20, 0.1]                     # apart, but on the same faces
    places = [{"mesh": "big", "M": M1[None], "layer": "Architecture", "export": None, "ovr": ()},
              {"mesh": "small", "M": M2[None], "layer": "Props", "export": None, "ovr": ()}]
    pr = coplanar_pairs(Gm(), places)
    assert [(a, b) for a, b, _n in pr] == [((0, 0), (1, 0))] and abs(abs(pr[0][2][2]) - 1) < 1e-6
    dups, shifts = overlays(Gm(), places)
    assert not dups and list(shifts) == [(1, 0)]
    assert np.allclose(np.abs(shifts[(1, 0)]), [0, 0, 0.4])         # the small one, off the shared plane


def test_mask_and_open_parts():
    from suu.plugins.unreal5.transfer import is_mask, open_parts, set_origin, xw
    rng = np.random.default_rng(0)
    cut = np.where(rng.random((64, 64)) < 0.3, 0, 255).astype(np.uint8)
    rough = rng.integers(60, 200, (64, 64)).astype(np.uint8)
    assert is_mask(cut) and not is_mask(rough) and not is_mask(np.full((8, 8), 255, np.uint8))
    quad = np.array([[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], float)
    plane = {"pos": quad, "idx": np.array([[0, 1, 2], [0, 2, 3]])}
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 100
    tet = {"pos": V, "idx": np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])}
    assert open_parts([plane, tet]) == {0}
    o = set_origin((300000.0, 600000.0, 325600.0, 625600.0))
    assert list(o) == [310000.0, 610000.0, 0.0] and np.allclose(xw([310000.0, 610000.0, 500.0]), [0, 5, 0])
    set_origin((0.0, 0.0, 0.0, 0.0))


def test_scene_spawns(tmp_path):
    from suu.core.transfer import scene_spawns
    p = tmp_path / "spawn.part"
    p.write_bytes(b"[main]\r\nobjects_count = 1\r\n[object_3]\r\nname = flesh_normal_su1\r\n"
                  b"position = 1.5,2.0,-3.0\r\n[object_3_spawndata]\r\nname = flesh_normal\r\n")
    assert scene_spawns(str(p)) == [("item:flesh_normal", 100003, [1.5, 2.0, -3.0], "", "")]
    assert scene_spawns(str(tmp_path / "none.part")) == []


def test_ladder_points():
    from suu.plugins.unreal5.transfer import ladder_points, set_origin
    from suu.core.xform import hpb_matrix, matrix_hpb
    set_origin((0.0, 0.0, 0.0, 0.0))
    a = np.radians(20)                                   # a ladder leaning 20 degrees, turned about Z
    Z = np.array([np.sin(a), 0, np.cos(a)])
    Y = np.array([np.cos(a), 0, -np.sin(a)])
    X = np.cross(Y, Z)
    ld = ladder_points([{"pos": np.array([100.0, 200.0, 300.0]), "x": X, "y": Y, "z": Z, "half": [40.0, 323.0, 20.0]}])[0]
    assert np.allclose(ld["pos"], [2, 3, 1]) and np.allclose(ld["half"], [0.4, 3.23, 0.2])
    R = np.array([ld["i"], ld["j"], ld["k"]])
    assert abs(np.linalg.det(R) - 1) < 1e-6 and R[1][1] > 0.9          # a rotation; the ladder's axis is up
    assert np.allclose(hpb_matrix(*matrix_hpb(R)), R, atol=1e-6)       # the game's angles give it back
    assert np.allclose(R[2], [Y[1], Y[2], Y[0]])                       # the normal: towards the climber


def test_nanite_pieces():
    """Nanite: byte planes with zigzag deltas, a strip of triangles, the error a budget allows"""
    from suu.plugins.unreal5 import nanite as N, transfer as T
    # two values a vertex, two bytes each: low plane, then mid plane; deltas 1, -1, 300 -> zigzag 2, 1, 600
    low = bytes([2, 0, 1, 0, 600 & 255, 0])
    mid = bytes([0, 0, 0, 0, 600 >> 8, 0])
    b = low + mid
    v, nxt = N._planes(b, [0, 6, 12], 2, 2, 3)
    assert v[:, 0].tolist() == [1, 0, 300] and v[:, 1].tolist() == [0, 0, 0] and nxt == [6, 12, 12]
    assert N._pop(np.array([0, 1, 0xFF, 0xFFFFFFFF])).tolist() == [0, 1, 8, 32]

    class P:                                   # a page of one cluster: a start triangle and one that goes on
        pass
    P.b = bytes(8) + struct.pack("<12I", 1, 0, 0, *([0] * 9))
    P.num_tris = np.array([2])
    P.disk, P.strip_at = 0, 8
    P.cdh = np.zeros((1, 9), np.int64)
    assert N._triangles(P, 0).tolist() == [[0, 1, 2], [0, 2, 3]]

    class G:
        def nanite_cuts(self, mesh, export, specs):
            return None if mesh == "plain" else [int(100_000 / sp[0]) for sp in specs]
    places = [{"mesh": "a", "export": None, "layer": "Props", "M": [0] * 10},
              {"mesh": "plain", "export": None, "layer": "Props", "M": [0]},
              {"mesh": "tree", "export": None, "layer": "TreesEnv", "M": [0] * 1000}]
    assert T.nanite_error(G(), places, 300_000) == (4.0, 250_000)

    class R:                                   # a pipe 60 x 4 x 60 cm: the thin side sets the error, not the 4 cm asked
        pass
    f = np.zeros((7, 1, 4), np.float32)
    f[4, 0, :3] = (30, 2, 30)
    Pg = type("Pg", (), {"b": bytes(16) + f.tobytes(), "n": 1, "gpu": 0})
    R._page = {0: Pg}
    assert abs(N.error_of(R, T.nanite_spec(4.0)) - 1.2) < 1e-6
    f[4, 0, :3] = (300, 200, 300)
    Pg.b = bytes(16) + f.tobytes()
    assert N.error_of(R, T.nanite_spec(4.0)) == 4.0
    assert T.nanite_error(G(), places, 10)[0] == T.NANITE_ERRORS[-1]
    assert T.nanite_error(G(), places[1:], 10) == (None, 0)
    assert N.find(b"\0" * 64 + b"NF" + b"\0" * 64, 0, 130, []) == -1


def test_textures_detail_and_dxt1():
    """opaque textures as DXT1; a layered material: flat colours + its base tile as an X-Ray detail texture; the
    textures stretched the most get the bigger size"""
    from suu.core import dds, dxt
    from suu.plugins.unreal5 import transfer as T
    from suu.plugins.unreal5.game import UeGame
    rng = np.random.default_rng(1)
    img = np.zeros((16, 16, 4), np.uint8)
    img[..., :3] = rng.integers(0, 255, (4, 4, 1, 1, 3)).repeat(4, 2).repeat(4, 3).transpose(0, 2, 1, 3, 4).reshape(16, 16, 3)
    img[:4, :4, :3] = (10, 200, 30)                       # a flat block: both colours equal
    img[..., 3] = 7
    d1 = dxt.dds_dxt1(img, with_mips=False)
    assert d1[84:88] == b"DXT1" and len(d1) == 128 + 16 * 8
    w, h, px, _i = dds.decode(d1)
    got = np.frombuffer(px, np.uint8).reshape(h, w, 4)
    assert (got[..., 3] == 255).all()                     # no block fell into DXT1's transparent mode
    w, h, px, _i = dds.decode(dxt.dds_dxt5(img, with_mips=False))
    assert np.array_equal(got[..., :3], np.frombuffer(px, np.uint8).reshape(h, w, 4)[..., :3])

    # metres per repeat: a 4 x 4 m quad over the whole picture, and the same tiled 8 times
    quad = {"pos": np.array([[0, 0, 0], [400, 0, 0], [400, 400, 0], [0, 400, 0]], np.float32),
            "uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), "idx": np.array([0, 1, 2, 0, 2, 3])}
    assert abs(T.uv_span(quad) - 4.0) < 1e-6
    tiled = {k: v for k, v in quad.items() if k != "_span"}
    tiled["uv"] = quad["uv"] * 8
    assert abs(T.uv_span(tiled) - 0.5) < 1e-6

    class G:                                              # a layered material: the base tile repeats 8 times
        def material_detail(self, key):
            return ("/Game/T_til_metal_01_D#1f", 8.0) if "layered" in key else None

        def detail_image(self, name, size=1024):
            return UeGame.detail_image(self, name, size)

        def _img(self, ref, size):
            a = np.zeros((4, 4, 4), np.uint8)
            a[..., :3] = (100, 50, 20)
            a[0, 0, :3] = (200, 100, 40)
            return a
    import tempfile
    tex = T.Textures(G(), tempfile.mkdtemp())
    name = tex.use("mat:/Game/M/MI_layered_wall@2a", False, span=20.0)
    k = name[len(T.FOLDER) + 1:].replace("\\", "/")
    dk, rep = tex.detail[k]
    assert rep == 8.0 and dk.startswith("detail/") and tex.src[dk].startswith("tile:") and dk in tex.sink.uses
    tex.use("mat:/Game/M/MI_layered_wall@2a", True)                    # its alpha copy: no detail
    tex.use("/Game/T_til_brick_D", False, span=1.0)
    assert len(tex.detail) == 1
    assert tex.size_of(k) == T.TEX_BIG and tex.size_of("t_til_brick_d") == T.TEX_SIZE
    det = tex._rgba(dk)                                   # around grey: colour over the tile's mean
    assert det.shape == (4, 4, 4) and abs(int(det[1, 1, 0]) - 120) <= 2 and abs(int(det[0, 0, 0]) - 240) <= 3
    assert abs(float(det[..., :3].mean()) - 127.5) < 3
