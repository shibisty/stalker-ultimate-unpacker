"""xrlc.light_points: the hemisphere and the sun as xrLC bakes them, on small scenes."""
import numpy as np

from suu.core import raycast, xrlc


def quad(y, half=50.0, flip=False):
    v = np.array([[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2]] if not flip else [[0, 1, 2], [0, 2, 3]], np.uint32)
    return v, f


def mesh_of(*parts):
    vs, fs, n = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    return raycast.Mesh(np.concatenate(vs), np.concatenate(fs))


SUN = np.array([0.3, -1.0, 0.2])


def light(mesh, p, n):
    return xrlc.light_points(mesh, np.array([p], float), np.array([n], float), SUN)


def test_open_floor():
    sky, sun = light(mesh_of(quad(0.0)), (0, 0, 0), (0, 1, 0))
    assert sky[0] == 1.0
    assert sun[0] == xrlc.SUN_LEVEL                # no cosine


def test_open_wall_sees_half_the_sky():
    sky, sun = light(mesh_of(quad(0.0)), (0, 1, 0), (-1, 0, 0))
    assert 0.4 < sky[0] < 0.6
    assert sun[0] == xrlc.SUN_LEVEL                # facing the sun (it comes from -x): lit, whatever the angle


def test_wall_away_from_the_sun():
    sky, sun = light(mesh_of(quad(0.0)), (0, 1, 0), (1, 0, 0))
    assert sun[0] == 0.0


def test_under_a_roof():
    sky, sun = light(mesh_of(quad(0.0), quad(3.0, half=5000.0)), (0, 0, 0), (0, 1, 0))
    assert sky[0] == 0.0 and sun[0] == 0.0


def test_soft_sun_edge():
    """a point at the very edge of a roof's shadow gets part of the sun's disc"""
    roof = (np.array([[-50, 3, -50], [0, 3, -50], [0, 3, 50], [-50, 3, 50]], np.float32),
            np.array([[0, 2, 1], [0, 3, 2]], np.uint32))
    m = mesh_of(quad(0.0), roof)
    L = -xrlc.np.asarray(SUN) / np.linalg.norm(SUN)
    edge_x = 0.0 - L[0] / L[1] * 3.0                # where the roof's edge throws its shadow on the floor
    xs = np.linspace(edge_x - 0.3, edge_x + 0.3, 61)
    P = np.stack([xs, np.full_like(xs, 0.001), np.zeros_like(xs)], 1)
    _sky, sun = xrlc.light_points(m, P, np.tile([0.0, 1.0, 0.0], (len(P), 1)), SUN)
    vals = set(np.round(sun / xrlc.SUN_LEVEL, 3))
    assert 0.0 in vals and 1.0 in vals and len(vals) > 2


def test_see_through_roof():
    """a roof of leaves that is 70% clear lets about 70% of the sky and the sun through"""
    from suu.core.shadow_scene import ShadowScene
    v, f = quad(0.0)
    rv, rf = quad(3.0, half=5000.0)
    tris = np.concatenate([v[f], rv[rf]])
    scene = ShadowScene(tris, [0.0, 0.0, 0.7, 0.7])
    P = np.stack([np.linspace(-5, 5, 400), np.zeros(400), np.zeros(400)], 1)
    sky, sun = xrlc.light_points(scene, P, np.tile([0.0, 1.0, 0.0], (400, 1)), SUN)
    assert 0.6 < sky.mean() < 0.8
    assert 0.6 < sun.mean() / xrlc.SUN_LEVEL < 0.8


def test_two_see_through_layers_multiply():
    from suu.core.shadow_scene import ShadowScene
    v, f = quad(0.0)
    a, af = quad(3.0, half=5000.0)
    b, bf = quad(6.0, half=5000.0)
    scene = ShadowScene(np.concatenate([v[f], a[af], b[bf]]), [0, 0, 0.5, 0.5, 0.5, 0.5])
    P = np.stack([np.linspace(-5, 5, 400), np.zeros(400), np.zeros(400)], 1)
    sky, _sun = xrlc.light_points(scene, P, np.tile([0.0, 1.0, 0.0], (400, 1)), SUN)
    assert 0.18 < sky.mean() < 0.32
