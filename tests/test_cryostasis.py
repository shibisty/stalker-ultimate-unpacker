"""Cryostasis plugin on synthetic files: AtmosFear chunks, a sector with a quad, an entity and a lamp emitter,
the scripts, TGA / BMP into DDS, a whole level read from a fake Data folder."""
import os
import struct

import numpy as np

from suu.plugins.cryostasis import atmos as A, game as G, images
from suu.core import dds


def ch(cid, data):
    return struct.pack("<II", cid, len(data)) + data


def fixed(names, width):
    return b"".join(n.encode().ljust(width, b"\0") for n in names)


def sector(name="room"):
    V = np.array([[0, 0, 0], [128, 0, 0], [128, 0, 128], [0, 0, 128]], np.float32)
    F = np.array([[0, 1, 2, 3]], np.uint32)
    UV = np.array([[0, 1, 1, 0, 0, 0, 1, 1]], np.float32)
    shaders = b"".join(struct.pack("<H", len(s) + 1) + s.encode() + b"\0" for s in ("Floor01",))
    body = ch(0x1003, name.encode().ljust(64, b"\0"))
    body += ch(0x1301, fixed(["player", "Bucket"], 32))
    body += ch(0x1302, np.array([[64, 0, 64], [256, 0, 0]], np.float32).tobytes())
    body += ch(0x1303, np.tile(np.eye(3, dtype=np.float32).reshape(-1), 2).tobytes())
    body += ch(0x1401, fixed(["lamp"], 32))
    body += ch(0x1405, np.array([0, 256, 0], np.float32).tobytes())
    body += ch(0x1406, np.eye(3, dtype=np.float32).tobytes())
    body += ch(0x140e, fixed(["emlight_point"], 64))
    stack = np.zeros(36, np.float32)
    stack[[0, 1, 2, 3, 6]] = [768, 255, 128, 0, 1.5]
    body += ch(0x1423, struct.pack("<I", 36) + stack.tobytes())
    body += ch(0x2000, b"") + ch(0x2023, V.tobytes()) + ch(0x2013, F.tobytes()) + ch(0x2020, UV.tobytes())
    body += ch(0x201a, np.zeros(1, np.uint32).tobytes()) + ch(0x2041, shaders) + ch(0x3000, b"")
    return struct.pack("<II", A.UBFC, 0) + body


SHADERS = """shader Floor01
{
   effect "specular.fx"
   texture_diffusemap levels\\floor01_d.tga
   if ( snowy )
   texture_diffusemap levels\\snow.tga
   material_metalsolid
}
"""
ENTITIES = "entity Bucket\n{\n  model entities\\bucket.cmf\n}\n"


def tga_bytes(w=4, h=2):
    px = np.arange(w * h * 4, dtype=np.uint8).reshape(h, w, 4)
    return struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32, 0x28) + px.tobytes(), px


def test_read_sector():
    u = sector()
    f = A.read(u)
    assert len(f["blocks"]) == 1 and f["blocks"][0]["name"] == "room"
    sh = A.parse_shaders(SHADERS)
    assert sh["floor01"]["diffuse"] == "levels/floor01_d.tga" and "material_metalsolid" in sh["floor01"]["flags"]
    parts = A.meshes(f, sh)
    assert len(parts) == 1 and parts[0]["idx"].shape == (2, 3) and parts[0]["mat"]["texture"] == "levels/floor01_d"
    P, F = parts[0]["pos"].astype(float), parts[0]["idx"]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    assert (n[:, 1] > 0).all()                       # the floor faces up in X-Ray's winding
    ents = A.entities(u)
    assert [e["type"] for e in ents] == ["player", "Bucket"]
    lamps = G.lamps(u)
    assert len(lamps) == 1 and abs(lamps[0]["range"] - 6.0) < 1e-6 and lamps[0]["pos"][1] == 2.0
    assert lamps[0]["color"][0] == 1.0 and lamps[0]["brightness"] == 1.5


def test_images():
    data, px = tga_bytes()
    img = images.tga(data)
    assert img.shape == (2, 4, 4) and (img[0, 0, :3] == px[0, 0, [2, 1, 0]]).all()
    d = images.dds(img)
    inf = dds.info(d)
    assert inf["width"] == 4 and inf["height"] == 2 and inf["mips"] == 3
    row = 4 * 3 + 0
    bmp = b"BM" + struct.pack("<IHHI", 54 + 2 * 12 + 0, 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, 3, 2, 1, 24, 0, 0, 0, 0, 0, 0)
    bmp += (bytes([0, 0, 255] * 3) + b"\0" * (12 - 9)) + (bytes([255, 0, 0] * 3) + b"\0" * (12 - 9))
    b = images.bmp(bmp)
    assert b.shape == (2, 3, 4) and tuple(b[0, 0, :3]) == (0, 0, 255) and tuple(b[1, 0, :3]) == (255, 0, 0)
    assert row == 12


def test_level_from_folder(tmp_path):
    d = tmp_path / "Data"
    (d / "Scripts" / "description" / "Materials" / "Default").mkdir(parents=True)
    (d / "Scripts" / "description" / "Materials" / "Default" / "a.cfg").write_text(SHADERS)
    (d / "Scripts" / "description" / "entities.cfg").write_text(ENTITIES)
    (d / "Scripts" / "description" / "characters.cfg").write_text("")
    (d / "Areas" / "LVL" / "Sectors").mkdir(parents=True)
    (d / "Areas" / "LVL" / "Sectors" / "level.csf").write_bytes(sector())
    (d / "Models" / "entities").mkdir(parents=True)
    (d / "Models" / "entities" / "bucket.cmf").write_bytes(sector("bucket"))
    (d / "Textures" / "levels").mkdir(parents=True)
    (d / "Textures" / "levels" / "floor01_d.tga").write_bytes(tga_bytes()[0])
    assert G.data_dir(str(tmp_path)) == str(d)
    g = G.Game(str(d))
    assert g.levels() == ["lvl"]
    lv = G.level(g, "lvl")
    assert len(lv["sectors"]) == 1 and lv["players"] == [[-0.5, 0.0, 0.5]]           # x mirrored into X-Ray
    assert [e["model"] for e in lv["entities"]] == ["entities/bucket.cmf"] and lv["entities"][0]["W"][3, 0] == -2.0
    P, F = lv["sectors"][0]["pos"].astype(float), lv["sectors"][0]["idx"]
    assert (np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])[:, 1] > 0).all()   # still facing up
    assert abs(lv["sectors"][0]["pos"].max() - 1.0) < 1e-6           # 128 units = 1 m
    assert dds.info(g.texture_dds("levels/floor01_d"))["width"] == 4
    from suu.plugins.cryostasis import scene
    r, start = scene.view_level(g, "lvl")
    assert start[0] == [-0.5, 0.0, 0.5] and r["placed"] == 1 and r["lamps"] == 1
    assert {m["texture"] for m in r["meshes"]} == {"cryostasis\\levels\\floor01_d"}


def test_people_and_spots():
    from suu.plugins.cryostasis import people
    bones = [{"name": n} for n in ("Bip01Red", "Bip01Red Pelvis", "Bip01Red L Thigh", "Bone_01Red00")]
    assert people.bone_names(bones) == ["bip01", "bip01_pelvis", "bip01_l_thigh", "bone_01red00"]
    assert people.kind_of("characters/actors/_hero/hero.cmf", None)[0] == "skip"
    assert people.kind_of("characters/actors/dogs/husky.cmf", None)[0].startswith("monster:dog")
    assert people.kind_of("characters/actors/fishes/fish02.cmf", {"bones": []})[0] == "prop"
    from suu.core.transfer.items import section_of, is_monster
    assert section_of("monster:dog|pseudodog") == ("dog", "pseudodog") and is_monster("monster:dog")
    u = sector()
    # a projector pointing down (its second row): a spot with the Fov as the cone
    import struct as st
    b = bytearray(u)
    i = b.index(b"emlight_point")
    b[i:i + 64] = b"emlight_projector".ljust(64, b"\0")
    j = b.index(st.pack("<II", 0x1423, 4 + 36 * 4)) + 8 + 4
    b[j + 7 * 4:j + 8 * 4] = st.pack("<f", 60.0)
    rot = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
    k = b.index(st.pack("<II", 0x1406, 36)) + 8
    b[k:k + 36] = rot.tobytes()
    lp = G.lamps(bytes(b))[0]
    assert np.allclose(lp["dir"], [0, -1, 0]) and abs(lp["cone"] - np.radians(60)) < 1e-6
    from suu.core.transfer.lamps import angles_of, merge
    from suu.core.xform import hpb_matrix
    x, y, z = angles_of([0.3, -0.8, 0.5])
    assert np.allclose(hpb_matrix(y, x, z)[2], np.array([0.3, -0.8, 0.5]) / np.linalg.norm([0.3, -0.8, 0.5]))
    assert len(merge([lp, dict(lp)])) == 2                                     # spots are not merged


def test_particles_static():
    from suu.core import particles as P, sdk, decompile_parts as dp
    L = sdk.part_ltx(sdk.guid())
    dp.particle_object(L, "object_0", "snow_0", "ghoul\\snow_effect", (1.0, 2.0, 3.0))
    L.w("main", "objects_count", 1)
    items = P.ps_part_items(L.bytes().decode("cp1251"))
    back = P.parse_ps_static(P.write_ps_static(items))
    assert back[0]["name"] == "ghoul\\snow_effect" and np.allclose(back[0]["matrix"][3, :3], [1, 2, 3])
    # an emitter slot with particles only (no light): a snow system, mirrored into X-Ray space
    u = bytearray(sector())
    i = u.index(b"emlight_point")
    u[i:i + 64] = b"".ljust(64, b"\0")
    extra = ch(0x140d, fixed(["gfx_snowstorm"], 64))
    body = bytes(u)
    k = body.index(struct.pack("<II", 0x140e, 64))
    body = body[:k] + extra + body[k:]
    fx = G.effects([body])
    assert len(fx) == 1 and fx[0]["kinds"][0] == "ghoul\\snow_effect" and fx[0]["pos"][1] == 2.0
    assert G.lamps(body) == []


def test_bump_and_ltx():
    from suu.plugins.cryostasis import scene
    from suu.core import dds as D
    n = np.zeros((8, 8, 4), np.uint8)
    n[..., 0], n[..., 1], n[..., 2], n[..., 3] = 200, 128, 230, 77           # x y z height
    b, e = images.bump(n)
    w, h, px, _i = D.decode(b)
    px = np.frombuffer(px, np.uint8).reshape(h, w, 4)
    assert abs(int(px[0, 0, 3]) - 200) <= 4 and abs(int(px[0, 0, 1]) - 230) <= 4 and abs(int(px[0, 0, 0]) - images.GLOSS) <= 4
    w, h, ex, _i = D.decode(e)
    assert np.frombuffer(ex, np.uint8).reshape(h, w, 4)[0, 0, 3] == 77
    text = "[association]\r\n\ta = b\r\n[specification]\r\n\tx = bump_mode[none], material[1.00]\r\n" \
           "\tcryostasis\\old = bump_mode[use:cryostasis\\old_bump], material[0.50]\r\n"
    out = scene.spec_lines(text, {"cryostasis\\old": "NEW"})
    assert out.count("cryostasis\\old ") == 1 and "NEW" in out and "[association]" in out
