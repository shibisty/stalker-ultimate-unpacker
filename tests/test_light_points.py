"""xrLC's LightPoint as ported (xrlc_light): small scenes with known answers from the sources' formulas."""
import numpy as np

from suu.core import raycast, xrlc_light as xl
from suu.core.shadow_scene import ShadowScene


def quad(y, half=50.0):
    v = np.array([[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], np.float64)
    return v[[[0, 2, 1], [0, 3, 2]]]


def scene(*tris, clear=None):
    t = np.concatenate(tris)
    return ShadowScene(t, np.zeros(len(t)) if clear is None else clear)


SUN = np.array([0.3, -1.0, 0.2])


def lp(sc, p, n, L=None):
    L = L or xl.Lights(SUN, (), 1, 1)
    rgb, sun, hemi = xl.light_point(sc, np.array([p], float), np.array([n], float), L)
    return rgb[0], sun[0], hemi[0]


def test_hemi_lights_are_the_sdk_dome():
    L = xl.Lights(SUN, (), 1, 1)
    assert len(L.hemi_dirs) == 26 and abs(L.hemi_energy * 26 - 2.0) < 1e-9
    assert len(L.sun_dirs) == 9 and abs(L.sun_energy * 9 - 1.0) < 1e-9
    assert len(xl.Lights(SUN, (), 3, 3).sun_dirs) == 49


def test_open_floor():
    _rgb, sun, hemi = lp(scene(quad(0.0)), (0, 0, 0), (0, 1, 0))
    assert abs(sun - 1.0) < 1e-6                       # all sun samples, no cosine (x 0.5 in the lightmap = 127)
    assert abs(hemi - 16 * 2 / 26) < 1e-6              # 16 dome lights above the horizon, 2/26 each


def test_wall_away_from_the_sun():
    _rgb, sun, _h = lp(scene(quad(0.0)), (0, 1, 0), (1, 0, 0))
    assert sun == 0.0


def test_under_a_roof():
    _rgb, sun, hemi = lp(scene(quad(0.0), quad(3.0, 5000.0)), (0, 0, 0), (0, 1, 0))
    assert sun == 0.0 and hemi == 0.0


def test_lamp_formula():
    """A = cos * colour * visible / (a0 + a1 r + a2 r^2), within range (x 1.1 already in the lamp)"""
    lamp = {"pos": (0, 2, 0), "color": (1.0, 0.5, 0.25), "range": 11.0, "a": (1.0, 0.0, 0.25)}
    L = xl.Lights(SUN, [lamp], 1, 1)
    rgb, _s, _h = lp(scene(quad(0.0)), (0, 0, 0), (0, 1, 0), L)
    att = 1.0 + 0.25 * 4
    assert np.allclose(rgb, np.array([1.0, 0.5, 0.25]) / att)
    rgb, _s, _h = lp(scene(quad(0.0)), (20, 0, 0), (0, 1, 0), L)
    assert np.allclose(rgb, 0)                         # out of range


def test_see_through_roof():
    """a roof whose texture passes 70% (mean of 1 - (a/255)^2) lets about 70% of the light through"""
    P = np.stack([np.linspace(-5, 5, 400), np.zeros(400), np.zeros(400)], 1)
    sc = scene(quad(0.0), quad(3.0, 5000.0), clear=np.array([0, 0, 0.7, 0.7]))
    _rgb, sun, hemi = xl.light_point(sc, P, np.tile([0.0, 1.0, 0.0], (400, 1)), xl.Lights(SUN, (), 1, 1))
    assert 0.6 < sun.mean() < 0.8
    assert 0.6 < hemi.mean() / (16 * 2 / 26) < 0.8


def test_regression():
    f = np.array([0.1, 0.4, 0.7, 1.0])
    s, b = xl.regression(f, 0.5 * f + 0.2)
    assert abs(s - 0.5) < 1e-9 and abs(b - 0.2) < 1e-9


def test_jittered_bake_fills_a_triangle():
    from suu.core import lightmap as lm
    tx = np.array([[[0, 0], [8, 0], [0, 8]]], np.float64)
    C = np.array([[[0, 0, 0], [8, 0, 0], [0, 0, 8]]], np.float64)
    Nc = np.tile([0.0, 1.0, 0.0], (1, 3, 1))

    class Atlas:
        pages = [None]

    out = lm.bake(Atlas(), [(0, tx, C, Nc)], lambda P, N, prog: (np.full(len(P), 0.5), np.full(len(P), 0.25)), jitter=9)
    _1, _2 = out[0]
    assert _2[2, 2, 0] == 128 and _1[2, 2, 3] == 64


def test_mu_fit_keeps_xrlc_o_test():
    """xrMU_Reference::calc_lighting: the regression's scale, then o_test on the model's sun (0) pulls the bias to
    the channel's mean - what the original levels have (their props and trees brighter than a plain fit)"""
    f = np.array([0.2, 0.3, 0.4, 0.5])
    y = 0.6 * f + 0.05
    cs, cb = xl.mu_fit(f, np.stack([y] * 5, 1))
    assert np.allclose(cs, 0.6) and np.allclose(cb, y.mean(), atol=1e-3)


def test_cs_cop_lamp_falloff():
    """xrLC of Clear Sky / Call of Pripyat: A = cos x (1/att - R x falloff), 0 at the (x 1.1) range"""
    lamp = {"pos": (0, 2, 0), "color": (1.0, 1.0, 1.0), "range": 11.0, "a": (1.0, 0.0, 0.25)}
    soc = xl.Lights(SUN, [lamp], 1, 1)
    cs = xl.Lights(SUN, [lamp], 1, 1, falloff=True)
    r_soc, _s, _h = lp(scene(quad(0.0)), (0, 0, 0), (0, 1, 0), soc)
    r_cs, _s, _h = lp(scene(quad(0.0)), (0, 0, 0), (0, 1, 0), cs)
    fall = 1.0 / (11.0 * (1.0 + 0.25 * 121.0))
    assert np.allclose(r_cs, r_soc - 2.0 * fall)


def _native():
    from suu.core.fast import native
    return native is not None and hasattr(native, "Shadow")


def test_see_through_layers_multiply():
    """getLastRP_Scale: every see-through face on the way multiplies what passes; with the Rust module exactly"""
    if not _native():
        return
    sc = scene(quad(0.0), quad(3.0, 5000.0), quad(3.5, 5000.0), clear=np.array([0, 0, 0.5, 0.5, 0.5, 0.5]))
    _rgb, sun, hemi = lp(sc, (0, 0, 0), (0, 1, 0))
    assert abs(sun - 0.25) < 1e-6
    assert abs(hemi - 0.25 * 16 * 2 / 26) < 1e-6


def test_two_sided_leaf_counts_once():
    """the same face twice (a two-sided leaf: the corners in the other order) is crossed once"""
    if not _native():
        return
    q = quad(3.0, 5000.0)
    sc = scene(quad(0.0), q, q[:, ::-1], clear=np.array([0, 0, 0.5, 0.5, 0.5, 0.5]))
    _rgb, sun, _h = lp(sc, (0, 0, 0), (0, 1, 0))
    assert abs(sun - 0.5) < 1e-6


def test_native_matches_python():
    """the Rust LightPoint (BVH) and the Python one (column grid) see the same opaque scene"""
    if not _native():
        return
    rng = np.random.default_rng(3)
    boxes = []
    for _ in range(60):                                   # random floating plates over a floor
        c = rng.uniform([-20, 0.5, -20], [20, 6, 20])
        h = rng.uniform(0.3, 3.0)
        v = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]]) + c
        boxes.append(v[[[0, 2, 1], [0, 3, 2]]])
    sc = scene(quad(0.0), *boxes)
    P = np.c_[rng.uniform(-20, 20, 3000), np.zeros(3000), rng.uniform(-20, 20, 3000)]
    N = np.tile([0.0, 1.0, 0.0], (3000, 1))
    lamp = {"pos": (1, 4, 2), "color": (1.0, 0.8, 0.6), "range": 15.0, "a": (1.0, 0.1, 0.05)}
    L = xl.Lights(SUN, [lamp], 2, 2)
    a = xl.light_point(sc, P, N, L)
    fast, sc.fast = sc.fast, None
    b = xl.light_point(sc, P, N, L)
    sc.fast = fast
    for x, y in zip(a, b):
        assert np.abs(np.asarray(x) - np.asarray(y)).max() < 1e-4
