"""light.part <-> level chunk 6 (the run-time lamps) and the lamps xrLC bakes into the static light."""
import struct

import numpy as np


from conftest import game_ref
from suu.core import decompile_parts as dp
from suu.core import sdk, xrlc

D3D_POINT, D3D_DIR = 1, 3


def rec(ctl=2, typ=D3D_POINT, col=(1.0, 0.8, 0.4), pos=(0.0, 0.0, 0.0), rng=10.0, att=(1.0, 0.0, 0.18)):
    r = bytearray(108)
    struct.pack_into("<II", r, 0, ctl, typ)
    struct.pack_into("<4f", r, 8, *col, 0.0)
    struct.pack_into("<3f", r, 56, *pos)
    struct.pack_into("<3f", r, 68, 0.0, -1.0 if typ == D3D_DIR else 0.0, 0.0 if typ == D3D_DIR else 1.0)
    struct.pack_into("<7f", r, 80, rng, 1.0, *att, 0.0, 0.0)
    return bytes(r)


def level_with(ch6):
    return struct.pack("<II", 6, len(ch6)) + ch6


def decompile(ch6):
    L, n = dp.lights(level_with(ch6), ("0", "0"))
    return L.text() if hasattr(L, "text") else L.bytes().decode("cp1251"), n


def records(ch6):
    return [ch6[q:q + 108] for q in range(0, len(ch6), 108)]


def colour(r):
    return struct.unpack_from("<3f", r, 8)


def edit(part, sect, key, value):
    """part text with one key of one section changed (as the scene editor saves it)"""
    out, cur = [], None
    for line in part.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s[1:-1]
        elif cur == sect and s.split("=")[0].strip() == key:
            line = f"{key} = {value}"
        out.append(line)
    return "\n".join(out) + "\n"


def drop(part, sect):
    out, cur = [], None
    for line in part.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s[1:-1]
        if cur != sect:
            out.append(line)
    return "\n".join(out) + "\n"


SUN = rec(ctl=1, typ=D3D_DIR, col=(0.5, 0.5, 0.5))
A = rec(pos=(1.0, 2.0, 3.0))
B = rec(pos=(-5.0, 0.0, 7.0), col=(0.2, 0.4, 0.9), rng=8.0)
# the original levels: every lamp twice, B's twin not next to it
DOUBLED = SUN + A + B + A + B


def test_roundtrip_single():
    ch6 = SUN + A + B
    part, n = decompile(ch6)
    assert n == 2
    assert dp.lights_chunk(ch6, part) == ch6


def test_twins_are_one_object():
    part, n = decompile(DOUBLED)
    assert n == 2
    o = sdk.parse_ltx(part)
    assert o["object_0"]["suu_twins"] == "2" and o["object_1"]["suu_twins"] == "3"
    out = dp.lights_chunk(DOUBLED, part)
    assert sorted(records(out)) == sorted(records(DOUBLED))


def test_twins_take_the_edit():
    part, _ = decompile(DOUBLED)
    part = edit(part, "object_1", "color", "1.000000,0.000000,0.000000,1.000000")
    out = records(dp.lights_chunk(DOUBLED, part))
    assert len(out) == 5
    at_b = [r for r in out if struct.unpack_from("<3f", r, 56) == (-5.0, 0.0, 7.0)]
    assert len(at_b) == 2 and all(colour(r) == (1.0, 0.0, 0.0) for r in at_b)


def old_style_part():
    """a light.part from before suu_twins: one object per record (light_2, light_3 = the twins of 0 and 1)"""
    part, _ = decompile(SUN + A + B)
    o = sdk.parse_ltx(part)
    extra = ""
    for src, n in (("object_0", 2), ("object_1", 3)):
        extra += f"[object_{n}]\n" + "".join(f"{k} = {v}\n" for k, v in o[src].items() if k != "name")
        extra += f"name = light_{n}\n"
    return part + extra


def test_old_part_edit_reaches_the_twin():
    part = old_style_part()
    part = edit(part, "object_3", "color", "0.000000,1.000000,0.000000,1.000000")   # light_3 = B's twin
    out = records(dp.lights_chunk(DOUBLED, part))
    at_b = [r for r in out if struct.unpack_from("<3f", r, 56) == (-5.0, 0.0, 7.0)]
    assert len(at_b) == 2 and all(colour(r) == (0.0, 1.0, 0.0) for r in at_b)
    at_a = [r for r in out if struct.unpack_from("<3f", r, 56) == (1.0, 2.0, 3.0)]
    assert at_a == [A, A]


def test_old_part_delete_removes_both():
    part = drop(old_style_part(), "object_0")
    out = records(dp.lights_chunk(DOUBLED, part))
    assert A not in out and out.count(B) == 2 and out[0] == SUN


def test_new_lamp_from_part_alone():
    part, _ = decompile(SUN + A)
    part += ("[object_9]\nclsid = 2\nname = light_new_0\nposition = 4,5,6\nrotation = 0,0,0\ntype = 1\n"
             "color = 0.5,0.5,0.5,1\nbrightness = 2\nrange = 6\nattenuation0 = 1\nattenuation1 = 0\nattenuation2 = 0.1\n")
    out = records(dp.lights_chunk(SUN + A, part))
    assert len(out) == 3
    assert struct.unpack_from("<3f", out[2], 56) == (4.0, 5.0, 6.0)
    assert colour(out[2]) == (1.0, 1.0, 1.0)
    assert struct.unpack_from("<f", out[2], 80)[0] == 6.0


def test_twin_lamps_bake_twice():
    """the original levels' lamps went to xrLC twice (two records each): they bake with twice the colour, whether
    the part has them as one object with suu_twins or as two objects (an older decompile)"""
    single = xrlc.scene_lamps(decompile(SUN + A + B)[0])
    for part in (decompile(DOUBLED)[0], old_style_part()):
        lamps = xrlc.scene_lamps(part)
        assert len(lamps) == 2
        assert {tuple(lp["pos"]) for lp in lamps} == {(1.0, 2.0, 3.0), (-5.0, 0.0, 7.0)}
        for lp, l1 in zip(sorted(lamps, key=lambda x: tuple(x["pos"])), sorted(single, key=lambda x: tuple(x["pos"]))):
            assert np.allclose(lp["color"], 2 * l1["color"])


def test_escape_chunk6():
    """the real SoC escape lamps: 20 lamps written twice; decompile + rebuild gives the same chunk"""
    from suu.core.ogf import chunks
    ch6 = chunks(open(game_ref("level"), "rb").read())[6]
    part, n = decompile(ch6)
    assert n == 20
    keys = lambda c: sorted(dp.lamp_key(r, 3) for r in records(c))  # noqa: E731
    assert keys(dp.lights_chunk(ch6, part)) == keys(ch6)
    assert len(xrlc.scene_lamps(part)) == 20
    assert len(xrlc.lamps_of_records(ch6)) == 40


def test_hanging_lamp_follows_its_light():
    """SoC escape: the lamp at Sidorovich's bunker exit is drawn by light_alarm_glass_0002 (a hanging lamp spawn
    object 1 m from the level light). A red light in the scene -> its packet red, the rest of the packet as it was."""
    from suu.core import spawn, spawner
    from suu.core.spawn_schema import ini_value
    data = open(game_ref("level.spawn"), "rb").read()
    obj = next(o for o in spawn.level_spawn(data) if o["name"] == "light_alarm_glass_0002")
    pr = spawner.spawn_props(data, obj)
    assert "lamp_i" in pr and pr["lamp"]["range"] > 0
    light0 = {"color": "0.894118,0.678431,0.368627,1.000000", "brightness": "1.000000", "range": "7.000000"}
    new = spawner.lamp_from_light(pr["lamp"], light0, {"color": "1.000000,0.000000,0.000000,1.000000"})
    assert new["color"] & 0xFFFFFF == 0xFF0000
    # the scene's typed keys as save_part writes them -> the edit the export finds -> the packet
    spd = {f"{pr['lamp_i'] + off + 1:06d}": ini_value(t, new[key]) for key, off, t in spawner.LAMP_KEYS}
    se = spawner.scene_spawn_edit({"spawndata": spd}, data, obj)
    assert se and se["lamp"]["color"] == new["color"]
    pk = data[obj["start"]:obj["end"]]
    out = spawner.edit_packet(pk, se)
    assert len(out) == len(pk)
    pr2 = spawner.spawn_props(out, {**obj, "start": 0, "end": len(out)})
    assert pr2["lamp"]["color"] == new["color"]
    assert abs(pr2["lamp"]["range"] - pr["lamp"]["range"]) < 1e-6
    assert pr2["custom"] == pr["custom"]
