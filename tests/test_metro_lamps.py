from suu.core.transfer import lamps as ml
from suu.plugins.metro import scene as ms


def test_lamp_fields_walk_back():
    for v in (118, 124, 128):
        b = ml.lamp_fields((2.0, 1.0, 0.5), 1.5, 8.0, v, True)
        assert ml._tail_end(b, 0, v) == len(b)


def test_colour_over_one_goes_to_brightness():
    import struct
    b = ml.lamp_fields((2.0, 1.0, 0.0), 1.0, 8.0, 118, False)
    argb, br = struct.unpack_from("<If", b)
    assert (argb >> 16) & 255 == 255 and abs(br - 2.0) < 1e-6


def test_special_surfaces():
    assert ms.special_surface("geometry\\default_aref")[0] == "def_shaders\\def_aref"
    assert ms.special_surface("geometry\\wallmark")[0] == "effects\\wallmarkmult"
    assert ms.special_surface("geometry\\wallmark_blend")[0] == "effects\\wallmarkblend"
    assert ms.special_surface("special\\invisible")[3] is False
    assert ms.special_surface("geometry\\default") is None
    assert ms.is_prop_visual("dynamic\\objects\\drezina\\drezina")
    assert not ms.is_prop_visual("dynamic\\human\\x")


def test_merge_and_shadows():
    L = [{"pos": (0, 0, 0), "color": (1, 1, 1), "brightness": 1.0, "range": 8.0},
         {"pos": (1, 0, 0), "color": (1, 1, 1), "brightness": 1.0, "range": 8.0},
         {"pos": (5, 0, 0), "color": (1, 1, 1), "brightness": 0.5, "range": 8.0},
         {"pos": (20, 0, 0), "color": (1, 1, 1), "brightness": 1.0, "range": 8.0}]
    m = ml.merge(L)
    assert len(m) == 3 and abs(m[0]["brightness"] - 1.3) < 1e-6 and m[0]["bulbs"] == 2
    assert [x["pos"][0] for x in m][1:] == [20, 5] and ml.pick_shadows(m) == [True, True, False]


def test_animators_whole_names():
    data = b"\x00ui_slow_blinking\x00koster\x00light\\light_omni_blue_idle\x00"
    L = ml.with_animators([{"anim": "slow_blinking"}, {"anim": "koster_02"}, {"anim": "light\\light_omni_blue_idle"}], data)
    assert [x["anim"] for x in L] == ["", "koster", "light\\light_omni_blue_idle"]
