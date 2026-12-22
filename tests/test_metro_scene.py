"""Metro level -> X-Ray SDK scene: shader and material tables, the baked light as points, opaque alpha."""
import struct

import numpy as np

from suu.plugins.metro import foura_level, scene as metro_scene


def test_engine_shaders():
    assert metro_scene._engine("geometry\\default", metro_scene.STATIC_SHADERS) is None
    assert metro_scene._engine("geometry\\default_aref", metro_scene.STATIC_SHADERS) == "def_shaders\\def_aref"
    assert metro_scene._engine("geometry\\wallmark", metro_scene.STATIC_SHADERS) == "effects\\wallmarkmult"
    assert metro_scene._engine("geometry\\wallmark_blend", metro_scene.STATIC_SHADERS) == "effects\\wallmarkblend"
    assert metro_scene._engine("models\\hair_aref", metro_scene.MU_SHADERS) == metro_scene.MU_DEFAULT


def test_material_of():
    names = ["default", "materials\\concrete", "materials\\metal", "materials\\wood", "materials\\earth"]
    assert metro_scene.material_of("materials\\concrete", names) == "materials\\concrete"
    assert metro_scene.material_of("materials\\metal_thin", names) == "materials\\metal"
    assert metro_scene.material_of("materials\\dirt_wet", names) == "materials\\earth"
    assert metro_scene.material_of("materials\\cheese", names) == "materials\\concrete"
    assert metro_scene.tex_name("Metro/Walls/brick_01") == "metro\\metro\\walls\\brick_01"


def test_light_points_cover_big_faces():
    side = foura_level.LMAP_SIDE
    lmap = np.zeros((side, side), np.uint8)
    lmap[:, side // 2:] = 64                                   # the right half of the map is lit
    pos = np.array([[0, 0, 0], [4, 0, 0], [0, 0, 4]], np.float32)       # one big triangle, 8 m^2
    uv2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], np.float32)
    m = {"pos": pos, "nor": np.tile([0, 1, 0], (3, 1)).astype(np.float32), "uv2": uv2,
         "idx": np.array([[0, 1, 2]]), "lmap": foura_level.LMAP_NAME}
    P, N, C, H = metro_scene.metro_light_points({"meshes": [m]}, lmap.tobytes(), cap=100_000)
    # Metro's own texels (every f-th each way to stay under the cap), all on the triangle
    assert 0.5 * 100_000 <= len(P) <= 1.1 * 100_000
    assert np.all(P[:, 0] >= -1e-3) and np.all(P[:, 2] >= -1e-3) and np.all(P[:, 0] + P[:, 2] <= 4 + 1e-3)
    lit = P[:, 0] > 2.01                                      # u = x / 4 > 0.5
    assert np.allclose(C[lit, 0], metro_scene.CARRY_RGB)      # the level's brightest is put at CARRY_RGB
    assert np.allclose(H[lit], metro_scene.CARRY_HEMI)
    assert np.all(C[P[:, 0] < 1.99, 0] == 0)
    assert np.allclose(N[:, 1], 1)


def test_unlit_triangles_left_out():
    side = foura_level.LMAP_SIDE
    lmap = np.full((side, side), 50, np.uint8)
    pos = np.array([[0, 0, 0], [4, 0, 0], [0, 0, 4], [100, 0, 0], [200, 0, 0], [100, 0, 100]], np.float32)
    uv2 = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], np.float32)
    m = {"pos": pos, "nor": np.tile([0, 1, 0], (6, 1)).astype(np.float32), "uv2": uv2,
         "idx": np.array([[0, 1, 2], [3, 4, 5]]), "lmap": foura_level.LMAP_NAME}
    assert list(metro_scene.unlit_triangles(m)) == [False, True]
    P, _N, _C, _H = metro_scene.metro_light_points({"meshes": [m]}, lmap.tobytes())
    assert len(P) and P[:, 0].max() <= 4 + 1e-3              # nothing on the unlit (huge) triangle


def test_small_fires():
    ents = [{"id": 1, "cls": "EFFECT", "parent": 0xFFFF, "pose": list(np.eye(4).ravel()[:12]) + [1, 2, 3, 1],
             "fields": [("particles", "", "campfire\\svecha")], "visual": "", "att_bone": "", "att_offset": None},
            {"id": 2, "cls": "EFFECT", "parent": 0xFFFF, "pose": list(np.eye(4).ravel()[:12]) + [1.1, 2, 3, 1],
             "fields": [("particles", "", "campfire\\svecha")], "visual": "", "att_bone": "", "att_offset": None},
            {"id": 3, "cls": "EFFECT", "parent": 0xFFFF, "pose": list(np.eye(4).ravel()[:12]) + [5, 0, 0, 1],
             "fields": [("particles", "", "campfire\\svecha_kerosinka")], "visual": "", "att_bone": "",
             "att_offset": None},
            {"id": 4, "cls": "EFFECT", "parent": 0xFFFF, "pose": list(np.eye(4).ravel()[:12]) + [9, 0, 0, 1],
             "fields": [("particles", "", "campfire\\zazgig")], "visual": "", "att_bone": "", "att_offset": None}]
    out = metro_scene.small_fires_of(ents)
    assert [o["kind"] for o in out] == ["candle", "lamp"]          # two candles within 0.3 m are one; a campfire is not
    assert np.allclose(out[0]["pos"], [1, 2, 3])
    assert metro_scene.fires_of(ents) == [[9.0, 0.0, 0.0]]


def test_opaque_alpha(tmp_path, monkeypatch):
    # a DXT5 4x4 with alpha 0: an opaque surface gets alpha 255, an alpha-tested one keeps it
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x1007, 4, 4, 16, 0, 1)
    struct.pack_into("<II4s", hdr, 76, 32, 4, b"DXT5")
    blk = bytes(8) + struct.pack("<HHI", 0xFFFF, 0xFFFF, 0)
    dds_ = bytes(hdr) + blk
    monkeypatch.setattr(metro_scene.foura_tex, "texture_dds", lambda read, base, max_side=4096: dds_)
    t = metro_scene._Textures(lambda p: None, str(tmp_path))
    t.use("a\\wall")
    t.use("a\\grate", alpha=True)
    t.write()
    wall = (tmp_path / "textures" / "metro" / "a" / "wall.dds").read_bytes()
    grate = (tmp_path / "textures" / "metro" / "a" / "grate.dds").read_bytes()
    assert wall[128:130] == b"\xff\xff" and wall[130:136] == bytes(6) and wall[136:] == blk[8:]
    assert grate == dds_


def test_texture_aliases_and_placeholder():
    import struct as st
    from suu.core import dds
    from suu.plugins.metro import foura_tex
    strings = [b"concrete\\old", b"concrete\\new", b"metal\\a", b"metal\\b"]
    recs = b"".join(st.pack("<IIBII", 0, 9, 4, a, b) for a, b in ((0, 1), (2, 3)))
    body = st.pack("<IIBI", 0xB173A2DC, len(recs) + 5, 4, 2) + recs
    tail = st.pack("<I", len(strings)) + b"".join(s + b"\0" for s in strings)
    data = bytes([4]) + st.pack("<II", 1, len(body)) + body + st.pack("<II", 2, len(tail)) + tail
    assert foura_tex.texture_aliases(data) == {"concrete/old": "concrete/new", "metal/a": "metal/b"}
    w, h, px, _ = dds.decode(foura_tex.placeholder_dds(100))
    assert (w, h) == (4, 4) and px[:4] == bytes([100, 100, 100, 255])
